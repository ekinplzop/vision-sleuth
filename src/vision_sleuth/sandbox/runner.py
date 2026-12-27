"""Subprocess-isolated Python/OpenCV verification sandbox runner."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision_sleuth.sandbox.ast_guard import SandboxSecurityError, validate_code

_WORKER_PATH = Path(__file__).resolve().parent / "_worker.py"


@dataclass
class SandboxResult:
    """Structured outcome of a sandbox execution."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    result: Any = None
    error_type: str | None = None
    error_message: str | None = None
    timed_out: bool = False
    elapsed_ms: float = 0.0


def _apply_posix_memory_limit(max_memory_mb: int) -> None:
    import resource

    limit_bytes = int(max_memory_mb) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))


class _WinJobObject:
    """Windows Job Object enforcing per-process memory limits and cleanup."""

    def __init__(self, max_memory_mb: int) -> None:
        import ctypes
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self._ctypes = ctypes
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._handle = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise OSError(f"CreateJobObjectW failed (winerr={ctypes.get_last_error()})")

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_PROCESS_MEMORY (0x0100) | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000)
        info.BasicLimitInformation.LimitFlags = 0x0100 | 0x2000
        info.ProcessMemoryLimit = int(max_memory_mb) * 1024 * 1024

        # JobObjectExtendedLimitInformation = 9
        ok = self._kernel32.SetInformationJobObject(
            self._handle,
            9,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            self.close()
            raise OSError("SetInformationJobObject failed")

    def assign(self, pid: int) -> None:
        # PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001)
        proc_handle = self._kernel32.OpenProcess(0x0100 | 0x0001, False, int(pid))
        if not proc_handle:
            raise OSError(
                f"OpenProcess failed for sandbox pid={pid} (winerr={self._ctypes.get_last_error()})"
            )
        try:
            ok = self._kernel32.AssignProcessToJobObject(self._handle, proc_handle)
            if not ok:
                raise OSError(
                    f"AssignProcessToJobObject failed for sandbox pid={pid} "
                    f"(winerr={self._ctypes.get_last_error()})"
                )
        finally:
            self._kernel32.CloseHandle(proc_handle)

    def terminate(self) -> None:
        if self._handle:
            self._kernel32.TerminateJobObject(self._handle, 1)

    def close(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


class SandboxRunner:
    """Runs AST-validated Python/OpenCV snippets in an isolated subprocess."""

    def __init__(
        self,
        default_timeout_s: float = 5.0,
        default_max_memory_mb: int = 512,
        max_code_bytes: int = 32768,
        max_ast_nodes: int = 2000,
        max_output_chars: int = 8192,
    ) -> None:
        self.default_timeout_s = default_timeout_s
        self.default_max_memory_mb = default_max_memory_mb
        self.max_code_bytes = max_code_bytes
        self.max_ast_nodes = max_ast_nodes
        self.max_output_chars = max_output_chars

    def run(
        self,
        code: str,
        image_path: str | Path | None = None,
        context: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        max_memory_mb: int | None = None,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        timeout = self.default_timeout_s if timeout_s is None else float(timeout_s)
        mem_mb = self.default_max_memory_mb if max_memory_mb is None else int(max_memory_mb)

        # Static AST gate before spawning any process
        try:
            validate_code(code, max_bytes=self.max_code_bytes, max_nodes=self.max_ast_nodes)
        except SandboxSecurityError as exc:
            return SandboxResult(
                ok=False,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        image_b64: str | None = None
        if image_path is not None:
            raw_bytes = Path(image_path).read_bytes()
            image_b64 = base64.b64encode(raw_bytes).decode("ascii")

        payload = json.dumps(
            {
                "code": code,
                "image_b64": image_b64,
                "context": context,
                "max_output_chars": self.max_output_chars,
                "max_code_bytes": self.max_code_bytes,
                "max_ast_nodes": self.max_ast_nodes,
            },
            ensure_ascii=False,
        )

        env = {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
        }
        if os.name == "nt":
            for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"):
                if key in os.environ:
                    env[key] = os.environ[key]

        job: _WinJobObject | None = None
        proc: subprocess.Popen[str] | None = None
        with tempfile.TemporaryDirectory(prefix="vs_sandbox_") as tmpdir:
            try:
                creationflags = 0
                preexec_fn = None
                if os.name == "nt":
                    job = _WinJobObject(mem_mb)
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                else:
                    preexec_fn = lambda: _apply_posix_memory_limit(mem_mb)  # noqa: E731

                proc = subprocess.Popen(
                    [sys.executable, "-I", str(_WORKER_PATH)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=tmpdir,
                    env=env,
                    creationflags=creationflags,
                    preexec_fn=preexec_fn,
                )
                if job is not None:
                    try:
                        job.assign(proc.pid)
                    except Exception:
                        proc.kill()
                        proc.communicate()
                        raise

                raw_out, raw_err = proc.communicate(input=payload, timeout=timeout)
            except subprocess.TimeoutExpired:
                if job is not None:
                    job.terminate()
                if proc is not None:
                    proc.kill()
                    proc.communicate()
                return SandboxResult(
                    ok=False,
                    error_type="TimeoutError",
                    error_message=f"Sandbox execution exceeded {timeout:.2f}s and was terminated",
                    timed_out=True,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            except Exception as exc:  # noqa: BLE001
                return SandboxResult(
                    ok=False,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            finally:
                if job is not None:
                    job.close()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_out = (raw_out or "").strip()
        if not raw_out:
            return SandboxResult(
                ok=False,
                stderr=(raw_err or "")[: self.max_output_chars],
                error_type="WorkerCrash",
                error_message=f"Worker exited with code {proc.returncode if proc else 'unknown'}",
                elapsed_ms=elapsed_ms,
            )

        try:
            data = json.loads(raw_out)
        except json.JSONDecodeError as exc:
            return SandboxResult(
                ok=False,
                stdout=raw_out[: self.max_output_chars],
                stderr=(raw_err or "")[: self.max_output_chars],
                error_type="WorkerProtocolError",
                error_message=f"Invalid worker JSON output: {exc}",
                elapsed_ms=elapsed_ms,
            )

        return SandboxResult(
            ok=bool(data.get("ok", False)),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            result=data.get("result"),
            error_type=data.get("error_type"),
            error_message=data.get("error_message"),
            timed_out=False,
            elapsed_ms=elapsed_ms,
        )
