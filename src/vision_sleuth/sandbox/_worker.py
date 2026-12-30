"""Isolated subprocess worker for VisionSleuth Python/OpenCV sandbox."""

from __future__ import annotations

import base64
import builtins
import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

from vision_sleuth.sandbox.ast_guard import (
    ALLOWED_IMPORTS,
    SandboxSecurityError,
    collect_imported_modules,
    validate_code,
)

_ALLOWED_TOP_LEVEL: frozenset[str] = frozenset(m.split(".", 1)[0] for m in ALLOWED_IMPORTS)
_BLOCKED_AUDIT_PREFIXES: tuple[str, ...] = (
    "os.",
    "subprocess.",
    "ctypes.",
    "socket.",
    "winreg.",
    "shutil.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "webbrowser.",
    "msvcrt.",
    "tempfile.",
    "pathlib.",
    "glob.",
    "sqlite3.",
)
_BLOCKED_AUDIT_EVENTS: frozenset[str] = frozenset(
    {
        "open",
        "compile",
        "sys.addaudithook",
        "sys.setprofile",
        "sys.settrace",
        "code.__new__",
        "function.__new__",
    }
)


def _install_audit_hook(allowed_code: Any | None = None) -> None:
    """Install a permanent CPython C-level audit hook blocking runtime escapes."""

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event in _BLOCKED_AUDIT_EVENTS:
            raise SandboxSecurityError(f"Runtime audit blocked event: {event}")
        if event.startswith(_BLOCKED_AUDIT_PREFIXES):
            raise SandboxSecurityError(f"Runtime audit blocked event: {event}")
        if event == "exec" and (allowed_code is None or not args or args[0] is not allowed_code):
            raise SandboxSecurityError("Runtime audit blocked dynamic exec()")
        if event == "import":
            mod_name = str(args[0]) if args else ""
            top = mod_name.split(".", 1)[0]
            if mod_name not in ALLOWED_IMPORTS and top not in _ALLOWED_TOP_LEVEL:
                raise SandboxSecurityError(f"Runtime audit blocked import: {mod_name}")

    sys.addaudithook(_audit_hook)

_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "ZeroDivisionError",
    "RuntimeError",
    "ArithmeticError",
    "AssertionError",
)


def _restricted_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise SandboxSecurityError("Relative imports are forbidden")
    if name == "PIL" and fromlist:
        for item in fromlist:
            if f"PIL.{item}" not in ALLOWED_IMPORTS:
                raise SandboxSecurityError(f"Import not allowed: PIL.{item}")
    elif name not in ALLOWED_IMPORTS:
        raise SandboxSecurityError(f"Import not allowed: {name}")
    return builtins.__import__(name, globals_dict, locals_dict, fromlist, level)


def _make_safe_builtins() -> dict[str, Any]:
    safe = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
    safe["__import__"] = _restricted_import
    return safe


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _format_sandbox_traceback(exc: BaseException, limit: int = 3) -> str:
    """Format in-memory `<sandbox>` traceback frames without invoking linecache/open()."""
    frames: list[str] = []
    tb = exc.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        if code.co_filename == "<sandbox>":
            frames.append(f'  File "{code.co_filename}", line {tb.tb_lineno}, in {code.co_name}')
        tb = tb.tb_next
    return "\n".join(frames[-limit:])


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    # Handle numpy scalars/arrays gracefully without importing numpy eagerly.
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return str(value)


def main() -> int:
    real_stdout = sys.stdout
    response: dict[str, Any] = {
        "ok": False,
        "stdout": "",
        "stderr": "",
        "result": None,
        "error_type": None,
        "error_message": None,
    }
    try:
        raw_payload = sys.stdin.read()
        payload = json.loads(raw_payload)
        code = str(payload["code"])
        image_b64 = payload.get("image_b64")
        context = payload.get("context")
        max_output_chars = int(payload.get("max_output_chars", 8192))
        max_bytes = int(payload.get("max_code_bytes", 32768))
        max_nodes = int(payload.get("max_ast_nodes", 2000))

        validate_code(code, max_bytes=max_bytes, max_nodes=max_nodes)

        sandbox_globals: dict[str, Any] = {
            "__builtins__": _make_safe_builtins(),
            "CONTEXT": context if context is not None else {},
            "RESULT": None,
        }

        if image_b64:
            import cv2  # Loaded before entering restricted exec
            import numpy as np

            raw_img = base64.b64decode(str(image_b64).encode("ascii"))
            arr = np.frombuffer(raw_img, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError("Failed to decode in-memory image bytes in sandbox worker")
            sandbox_globals["IMAGE"] = img
        else:
            sandbox_globals["IMAGE"] = None

        # Pre-import validated allowlist modules before arming the C-level audit hook
        # so C-extension startup (e.g. numpy/cv2/PIL internal imports) completes safely.
        for mod_name in collect_imported_modules(code):
            builtins.__import__(mod_name)

        if "numpy" in sys.modules:
            import numpy as _np

            _ = _np.random.default_rng(0)
            _ = _np.random.default_rng()

        compiled = compile(code, "<sandbox>", "exec")
        _install_audit_hook(allowed_code=compiled)
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            exec(compiled, sandbox_globals, sandbox_globals)

        response["ok"] = True
        response["stdout"] = _truncate(out_buf.getvalue(), max_output_chars)
        response["stderr"] = _truncate(err_buf.getvalue(), max_output_chars)
        response["result"] = _json_safe(sandbox_globals.get("RESULT"))
    except SandboxSecurityError as exc:
        response["error_type"] = type(exc).__name__
        response["error_message"] = str(exc)
    except MemoryError:
        response["error_type"] = "MemoryError"
        response["error_message"] = "Sandbox memory limit exceeded"
    except Exception as exc:  # noqa: BLE001
        response["error_type"] = type(exc).__name__
        tb_text = _format_sandbox_traceback(exc, limit=3)
        response["error_message"] = f"{exc}\n{tb_text}" if tb_text else str(exc)

    real_stdout.write(json.dumps(response, ensure_ascii=False))
    real_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
