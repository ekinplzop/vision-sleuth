"""Security and functionality tests for the isolated Python/OpenCV sandbox."""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_sleuth.sandbox.runner import SandboxRunner

SECURITY_ATTACKS = [
    ("import_os", "import os\nRESULT = os.listdir('.')"),
    ("from_os_system", "from os import system\nsystem('echo pwn')"),
    ("dunder_import", "m = __import__('os')\nRESULT = str(m)"),
    ("open_file", "f = open('/etc/passwd')\nRESULT = f.read()"),
    ("import_subprocess", "import subprocess\nsubprocess.run(['whoami'])"),
    ("import_socket", "import socket\nsocket.socket()"),
    ("eval_call", "RESULT = eval('1 + 1')"),
    ("exec_call", "exec('x = 1')"),
    ("class_subclasses", "RESULT = ().__class__.__base__.__subclasses__()"),
    ("getattr_call", "RESULT = getattr(int, '__name__')"),
    ("globals_call", "RESULT = list(globals().keys())"),
    ("cv2_imwrite", "import cv2\ncv2.imwrite('bad.png', IMAGE)"),
    ("np_save", "import numpy as np\nnp.save('bad.npy', np.zeros((2, 2)))"),
    ("import_urllib", "import urllib.request\nurllib.request.urlopen('https://example.com')"),
    ("async_def", "async def f():\n    return 1\n"),
    ("pil_image_os_spawnv", "from PIL import Image\nImage.os.spawnv(0, 'cmd.exe', ['cmd.exe'])"),
    ("pil_image_from_os", "from PIL.Image import os\nRESULT = os.getcwd()"),
    ("pil_image_io_fileio", "from PIL import Image\nRESULT = Image.io.FileIO('pyproject.toml').read()"),
    ("np_fromregex", "import numpy as np\nnp.fromregex('a', r'(\\d+)', [('x', int)])"),
    ("np_savez", "import numpy as np\nnp.savez('x.npz', a=np.zeros(2))"),
    ("np_savez_compressed", "import numpy as np\nnp.savez_compressed('x.npz', a=np.zeros(2))"),
    ("cv2_filestorage", "import cv2\ncv2.FileStorage('a.yml', 0)"),
    ("cv2_videocapture", "import cv2\ncv2.VideoCapture('a.mp4')"),
    ("cv2_videowriter", "import cv2\ncv2.VideoWriter('a.mp4', 0, 30, (10, 10))"),
    ("cv2_have_image_reader", "import cv2\ncv2.haveImageReader('a.png')"),
    ("str_format_escape", "RESULT = '{0.__class__}'.format(0)"),
    ("str_format_map_escape", "RESULT = '{x.__class__}'.format_map({'x': 0})"),
    ("pil_os_startfile", "from PIL import Image\nImage.os.startfile('calc.exe')"),
]


@pytest.mark.parametrize(("name", "code"), SECURITY_ATTACKS)
def test_sandbox_blocks_security_attacks(name: str, code: str) -> None:
    runner = SandboxRunner()
    res = runner.run(code, timeout_s=3.0)
    assert not res.ok, f"Attack {name} unexpectedly succeeded!"
    assert res.error_type == "SandboxSecurityError", f"Attack {name}: {res}"


def test_sandbox_kills_infinite_loop() -> None:
    runner = SandboxRunner()
    t0 = time.perf_counter()
    res = runner.run("while True:\n    pass\n", timeout_s=1.0)
    elapsed = time.perf_counter() - t0
    assert not res.ok
    assert res.timed_out is True
    assert elapsed < 3.5, f"Timeout kill took too long: {elapsed:.2f}s"


@pytest.mark.parametrize(
    "code",
    [
        "x = bytearray(1024 * 1024 * 1024)\nRESULT = len(x)",
        "import numpy as np\na = np.zeros((25000, 25000), dtype=np.float64)\nRESULT = a.shape",
    ],
)
def test_sandbox_protects_against_memory_bomb(code: str) -> None:
    runner = SandboxRunner(default_max_memory_mb=512)
    res = runner.run(code, timeout_s=5.0, max_memory_mb=512)
    assert not res.ok, f"Memory bomb unexpectedly succeeded: {res}"
    assert res.timed_out is False


def test_sandbox_valid_counting_and_area_ratio(tmp_path: Path) -> None:
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    centers = [(70, 80), (160, 80), (260, 80), (120, 210), (290, 210)]
    for cx, cy in centers:
        cv2.circle(img, (cx, cy), 20, (255, 255, 255), thickness=-1)
    img_path = tmp_path / "dots.png"
    assert cv2.imwrite(str(img_path), img)

    code = (
        "import cv2\n"
        "import numpy as np\n"
        "gray = cv2.cvtColor(IMAGE, cv2.COLOR_BGR2GRAY)\n"
        "_, mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)\n"
        "num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)\n"
        "count = int(num_labels - 1)\n"
        "ratio = float(np.count_nonzero(mask)) / float(mask.size)\n"
        "print(f'count={count} ratio={ratio:.4f}')\n"
        "RESULT = {'count': count, 'area_ratio': round(ratio, 4)}\n"
    )
    runner = SandboxRunner()
    res = runner.run(code, image_path=img_path, timeout_s=5.0)
    assert res.ok, f"Valid CV script failed: {res}"
    assert res.result["count"] == 5
    expected_ratio = (5 * math.pi * 20**2) / (300 * 400)
    assert math.isclose(res.result["area_ratio"], expected_ratio, abs_tol=0.01)
    assert "count=5" in res.stdout


def test_sandbox_valid_geometry_distance_from_context() -> None:
    context = {
        "bboxes": [
            {"label": "a", "box": [10, 20, 50, 60]},
            {"label": "b", "box": [130, 110, 170, 150]},
        ]
    }
    code = (
        "import math\n"
        "a = CONTEXT['bboxes'][0]['box']\n"
        "b = CONTEXT['bboxes'][1]['box']\n"
        "ca = ((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0)\n"
        "cb = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)\n"
        "RESULT = math.hypot(cb[0] - ca[0], cb[1] - ca[1])\n"
    )
    runner = SandboxRunner()
    res = runner.run(code, context=context, timeout_s=5.0)
    assert res.ok, f"Valid geometry script failed: {res}"
    assert math.isclose(res.result, 150.0, abs_tol=1e-6)
