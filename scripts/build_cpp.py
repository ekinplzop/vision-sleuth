"""Build script for the optional C++20 / pybind11 acceleration extension."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_DIR = REPO_ROOT / "cpp"
BUILD_DIR = CPP_DIR / "build"


def _find_vs_install() -> Path | None:
    """Locate Visual Studio installation path via vswhere.exe on Windows."""
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        res = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            path = Path(res.stdout.strip().splitlines()[0])
            if path.is_dir():
                return path
    for year in ("2022", "2019"):
        for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
            candidate = Path(rf"C:\Program Files\Microsoft Visual Studio\{year}\{edition}")
            if (candidate / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").is_file():
                return candidate
    return None


def _get_pybind11_cmake_dir() -> Path:
    import pybind11

    return Path(pybind11.get_cmake_dir())


def _build_windows() -> None:
    cmake_exe = shutil.which("cmake")
    ninja_exe = shutil.which("ninja")
    vcvars: Path | None = None

    vs_path = _find_vs_install()
    if vs_path is not None:
        vc_cand = vs_path / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if vc_cand.is_file():
            vcvars = vc_cand
        if cmake_exe is None:
            cand = vs_path / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin" / "cmake.exe"
            if cand.is_file():
                cmake_exe = str(cand)
        if ninja_exe is None:
            cand = vs_path / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja" / "ninja.exe"
            if cand.is_file():
                ninja_exe = str(cand)

    if cmake_exe is None:
        raise RuntimeError("cmake.exe not found on PATH or inside Visual Studio.")

    pybind_dir = _get_pybind11_cmake_dir()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    generator_args = ["-G", "Ninja"] if ninja_exe else []
    ninja_arg = f'-DCMAKE_MAKE_PROGRAM="{ninja_exe}"' if ninja_exe else ""

    configure_cmd = (
        f'"{cmake_exe}" -S "{CPP_DIR}" -B "{BUILD_DIR}" '
        f"{' '.join(generator_args)} "
        f"-DCMAKE_BUILD_TYPE=Release "
        f'-DPython3_EXECUTABLE="{sys.executable}" '
        f'-Dpybind11_DIR="{pybind_dir}" '
        f"{ninja_arg}"
    ).strip()
    build_cmd = f'"{cmake_exe}" --build "{BUILD_DIR}" --config Release'

    if vcvars is not None:
        bat_lines = [
            "@echo off",
            f'call "{vcvars}"',
            "if errorlevel 1 exit /b %errorlevel%",
            configure_cmd,
            "if errorlevel 1 exit /b %errorlevel%",
            build_cmd,
            "if errorlevel 1 exit /b %errorlevel%",
        ]
    else:
        bat_lines = [
            "@echo off",
            configure_cmd,
            "if errorlevel 1 exit /b %errorlevel%",
            build_cmd,
            "if errorlevel 1 exit /b %errorlevel%",
        ]

    bat_path = BUILD_DIR / "_build_cpp.bat"
    bat_path.write_text("\r\n".join(bat_lines) + "\r\n", encoding="utf-8")

    print(f"Building C++20 _cpp_ops with:\n  {configure_cmd}\n  {build_cmd}")
    try:
        proc = subprocess.run(["cmd.exe", "/c", str(bat_path)], cwd=REPO_ROOT, check=False)
    finally:
        if bat_path.is_file():
            bat_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ build failed with exit code {proc.returncode}")


def _build_posix() -> None:
    cmake_exe = shutil.which("cmake")
    if cmake_exe is None:
        raise RuntimeError("cmake not found on PATH.")
    pybind_dir = _get_pybind11_cmake_dir()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    cfg = [
        cmake_exe,
        "-S",
        str(CPP_DIR),
        "-B",
        str(BUILD_DIR),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython3_EXECUTABLE={sys.executable}",
        f"-Dpybind11_DIR={pybind_dir}",
    ]
    if shutil.which("ninja"):
        cfg.extend(["-G", "Ninja"])
    subprocess.run(cfg, cwd=REPO_ROOT, check=True)
    subprocess.run([cmake_exe, "--build", str(BUILD_DIR), "--config", "Release"], cwd=REPO_ROOT, check=True)


def main() -> int:
    if os.name == "nt":
        _build_windows()
    else:
        _build_posix()

    # Verify import cleanly
    verify_cmd = [
        sys.executable,
        "-c",
        (
            "import vision_sleuth.ops as ops; "
            "assert ops.HAS_CPP_OPS, 'HAS_CPP_OPS is False after build!'; "
            "import vision_sleuth.ops._cpp_ops as ext; "
            "print('Built and verified:', ext.__file__)"
        ),
    ]
    subprocess.run(verify_cmd, cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
