"""VisionSleuth automated gate audit script (ROADMAP §4.2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = (
    "pyproject.toml",
    ".gitignore",
    "docs/ROADMAP.md",
    "docs/PROGRESS.md",
    "scripts/check_env_5070ti.py",
    "scripts/audit.py",
)

FORBIDDEN_EXTS = {".pt", ".pth", ".safetensors", ".onnx", ".ckpt"}
FORBIDDEN_DIRS = {"models", "data"}
LEAKAGE_TOKENS = (
    "ground_truth",
    "gt_answer",
    "gold_answer",
    "correct_option",
    "expected_answer",
)

# Matches real absolute Windows or POSIX user home paths while ignoring literal doc placeholders.
WINDOWS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?:[^\s`\"'<>|*?\r\n]+)")
POSIX_USER_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/[^\s`\"'<>|*?\r\n/]+")
ALLOWED_PATH_PLACEHOLDERS = (
    r"C:\Users\...",
    r"D:\...",
    "/home/<user>/",
    "/home/<user>",
)


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _check_git_worktree(allow_dirty: bool) -> tuple[bool, str]:
    if not (REPO_ROOT / ".git").exists():
        return False, "not a git repository"

    status = _run(["git", "status", "--porcelain", "-uall"])
    if status.returncode != 0:
        return False, f"git status failed: {status.stderr.strip()}"

    lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
    forbidden_hits: list[str] = []

    tracked = _run(["git", "ls-files"])
    all_paths = set(tracked.stdout.splitlines())
    for ln in lines:
        rel = ln[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        all_paths.add(rel)

    for rel in sorted(all_paths):
        p = Path(rel)
        if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example") or p.suffix.lower() in FORBIDDEN_EXTS or p.parts and p.parts[0] in FORBIDDEN_DIRS:
            forbidden_hits.append(rel)

    if forbidden_hits:
        return False, f"forbidden files detected: {forbidden_hits[:10]}"

    if lines and not allow_dirty:
        return False, f"dirty worktree ({len(lines)} entries); commit changes or pass --allow-dirty"

    suffix = " (allow-dirty)" if lines and allow_dirty else ""
    return True, f"clean={len(lines) == 0}{suffix}"


def _check_required_files() -> tuple[bool, str]:
    missing = [rel for rel in REQUIRED_FILES if not (REPO_ROOT / rel).is_file()]
    if missing:
        return False, f"missing required files: {missing}"
    return True, f"{len(REQUIRED_FILES)} required files present"


def _check_tests_and_lint(cpu_only: bool) -> tuple[bool, str]:
    pytest_cmd = [sys.executable, "-m", "pytest", "-q"]
    if cpu_only:
        pytest_cmd.extend(["-m", "not gpu"])
    proc = _run(pytest_cmd)
    if proc.returncode != 0:
        detail = (proc.stdout + "\n" + proc.stderr).strip()[-400:]
        return False, f"pytest failed: {detail}"
    pytest_summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"

    ruff_proc = _run([sys.executable, "-m", "ruff", "check", "src", "tests", "scripts", "benchmarks"])
    if ruff_proc.returncode != 0:
        detail = (ruff_proc.stdout + "\n" + ruff_proc.stderr).strip()[-400:]
        return False, f"ruff failed: {detail}"

    return True, f"pytest=({pytest_summary}); ruff=ok"


def _check_manifests() -> tuple[bool, str]:
    manifest_dir = REPO_ROOT / "benchmarks" / "manifests"
    sha_files = sorted(manifest_dir.glob("*.sha256")) if manifest_dir.is_dir() else []
    if not sha_files:
        return True, "0 manifest files (pre-Phase 4)"

    mismatches: list[str] = []
    verified = 0
    for sha_file in sha_files:
        for line in sha_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(None, 1)
            if len(parts) != 2:
                mismatches.append(f"malformed line in {sha_file.name}: {stripped}")
                continue
            expected_hash, target_rel = parts[0].lower(), parts[1].lstrip("*").strip()
            target = (REPO_ROOT / target_rel).resolve()
            if not target.is_file():
                mismatches.append(f"missing manifest target: {target_rel}")
                continue
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != expected_hash:
                mismatches.append(f"sha256 mismatch for {target_rel}")
            else:
                verified += 1

    if mismatches:
        return False, f"manifest failures: {mismatches[:5]}"
    return True, f"{len(sha_files)} manifest(s), {verified} file(s) verified"


def _check_eval_leakage() -> tuple[bool, str]:
    roots = [
        REPO_ROOT / "src" / "vision_sleuth" / "agent",
        REPO_ROOT / "src" / "vision_sleuth" / "tools",
    ]
    extra_files = [REPO_ROOT / "scripts" / "run_eval.py"]
    hits: list[str] = []
    scanned = 0
    targets: list[Path] = []
    for root in roots:
        if root.is_dir():
            targets.extend(sorted(root.rglob("*.py")))
    for ef in extra_files:
        if ef.is_file():
            targets.append(ef)
    for py_file in targets:
        scanned += 1
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            lower = line.lower()
            for token in LEAKAGE_TOKENS:
                if token in lower:
                    rel = py_file.relative_to(REPO_ROOT).as_posix()
                    hits.append(f"{rel}:{lineno}:{token}")
    if hits:
        return False, f"potential leakage tokens: {hits[:10]}"
    return True, f"0 leakage hits across {scanned} files"


def _check_bench_schema() -> tuple[bool, str]:
    bench_dir = REPO_ROOT / "benchmarks"
    json_files = sorted(bench_dir.glob("*.json")) if bench_dir.is_dir() else []
    if not json_files:
        return True, "0 benchmark JSON files"

    invalid: list[str] = []
    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            invalid.append(f"{jf.name}: invalid JSON ({exc})")
            continue
        if not isinstance(payload, (dict, list)):
            invalid.append(f"{jf.name}: top-level value must be dict or list")

    if invalid:
        return False, f"invalid benchmark JSON: {invalid}"
    return True, f"{len(json_files)} benchmark JSON file(s) valid"


def _is_placeholder(match_text: str) -> bool:
    return any(match_text.startswith(ph) or match_text == ph for ph in ALLOWED_PATH_PLACEHOLDERS)


def _check_local_paths() -> tuple[bool, str]:
    targets: list[Path] = []
    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        targets.append(readme)
    docs_dir = REPO_ROOT / "docs"
    if docs_dir.is_dir():
        targets.extend(sorted(docs_dir.rglob("*.md")))

    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pattern in (WINDOWS_PATH_RE, POSIX_USER_PATH_RE):
                for m in pattern.finditer(line):
                    val = m.group(0)
                    if _is_placeholder(val):
                        continue
                    hits.append(f"{rel}:{lineno}:{val}")

    if hits:
        return False, f"local absolute path leak(s): {hits[:10]}"
    return True, f"0 local paths across {len(targets)} markdown file(s)"


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionSleuth automated gate audit.")
    parser.add_argument("--cpu-only", action="store_true", help="Skip GPU-marked tests.")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow uncommitted changes in the git worktree.",
    )
    args = parser.parse_args()

    checks = [
        ("git.worktree", lambda: _check_git_worktree(args.allow_dirty)),
        ("required.files", _check_required_files),
        ("tests.unit", lambda: _check_tests_and_lint(args.cpu_only)),
        ("bench.manifests", _check_manifests),
        ("eval.leakage", _check_eval_leakage),
        ("bench.schema", _check_bench_schema),
        ("docs.local-paths", _check_local_paths),
    ]

    all_ok = True
    print("=== VisionSleuth Audit ===")
    for name, fn in checks:
        ok, detail = fn()
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not ok:
            all_ok = False

    print(f"\n=== AUDIT RESULT: {'PASS' if all_ok else 'FAIL'} ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
