"""Static AST allowlist validator for the VisionSleuth Python/OpenCV sandbox."""

from __future__ import annotations

import ast

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "json",
        "re",
        "fractions",
        "decimal",
        "numpy",
        "cv2",
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
        "PIL.ImageStat",
        "PIL.ImageFilter",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "dir",
        "type",
        "object",
        "memoryview",
        "help",
        "exit",
        "quit",
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "pathlib",
        "shutil",
        "ctypes",
        "importlib",
        "builtins",
        "io",
        "pickle",
        "marshal",
        "tempfile",
        "signal",
        "threading",
        "multiprocessing",
        "asyncio",
        "mro",
        "bltns",
        "enum",
        "codecs",
        "subclasses",
    }
)

FORBIDDEN_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "imread",
        "imwrite",
        "imsave",
        "imreadmulti",
        "imwritemulti",
        "tofile",
        "fromfile",
        "fromregex",
        "save",
        "savez",
        "savez_compressed",
        "load",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "memmap",
        "FileStorage",
        "VideoCapture",
        "VideoWriter",
        "haveImageReader",
        "haveImageWriter",
        "open",
        "startfile",
        "FileIO",
        "BufferedReader",
        "BufferedWriter",
        "TextIOWrapper",
        "format",
        "format_map",
        "read_bytes",
        "read_text",
        "write_bytes",
        "write_text",
        "system",
        "popen",
        "spawn",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "forkpty",
        "kill",
        "killpg",
        "remove",
        "unlink",
        "rmdir",
        "mkdir",
        "makedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "link",
        "symlink",
    }
)


class SandboxSecurityError(ValueError):
    """Raised when user/agent code violates sandbox AST policy."""


def _is_module_allowed(name: str) -> bool:
    return name in ALLOWED_IMPORTS


_FORBIDDEN_MATCH_NODES: tuple[type[ast.AST], ...] = tuple(
    getattr(ast, name)
    for name in (
        "Match",
        "MatchAs",
        "MatchClass",
        "MatchMapping",
        "MatchOr",
        "MatchSequence",
        "MatchSingleton",
        "MatchStar",
        "MatchValue",
    )
    if hasattr(ast, name)
)


def _validate_identifier(name: str, context: str) -> None:
    if name.startswith("_"):
        raise SandboxSecurityError(f"Private/dunder {context} forbidden: {name}")
    if name in FORBIDDEN_NAMES:
        raise SandboxSecurityError(f"Forbidden {context}: {name}")
    if name in FORBIDDEN_ATTR_CALLS:
        raise SandboxSecurityError(f"Forbidden {context}: {name}")


def collect_imported_modules(code: str) -> list[str]:
    """Return ordered allowed module names imported by an AST-validated snippet."""
    tree = ast.parse(code, filename="<sandbox>", mode="exec")
    modules: list[str] = []
    seen: set[str] = set()

    def _add(mod: str) -> None:
        if mod in ALLOWED_IMPORTS and mod not in seen:
            seen.add(mod)
            modules.append(mod)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "PIL":
                _add("PIL")
                for alias in node.names:
                    _add(f"PIL.{alias.name}")
            else:
                _add(module)
    return modules


def validate_code(code: str, max_bytes: int = 32768, max_nodes: int = 2000) -> None:
    """Validate Python source code against the sandbox AST security policy."""
    if not isinstance(code, str) or not code.strip():
        raise SandboxSecurityError("Empty code snippet")

    encoded = code.encode("utf-8")
    if len(encoded) > max_bytes:
        raise SandboxSecurityError(f"Code exceeds max size ({len(encoded)} > {max_bytes} bytes)")

    try:
        tree = ast.parse(code, filename="<sandbox>", mode="exec")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error: {exc.msg} (line {exc.lineno})") from exc

    for node_count, node in enumerate(ast.walk(tree), start=1):
        if node_count > max_nodes:
            raise SandboxSecurityError(f"AST node limit exceeded (> {max_nodes})")

        if isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
            raise SandboxSecurityError(f"Async syntax is forbidden: {type(node).__name__}")

        if _FORBIDDEN_MATCH_NODES and isinstance(node, _FORBIDDEN_MATCH_NODES):
            raise SandboxSecurityError(f"Pattern matching syntax is forbidden: {type(node).__name__}")

        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_module_allowed(alias.name):
                    raise SandboxSecurityError(f"Import not allowed: {alias.name}")
                if alias.asname is not None:
                    _validate_identifier(alias.asname, "import alias")

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise SandboxSecurityError("Relative imports are forbidden")
            module = node.module or ""
            if module == "PIL":
                for alias in node.names:
                    full = f"PIL.{alias.name}"
                    if alias.name == "*" or not _is_module_allowed(full):
                        raise SandboxSecurityError(f"Import not allowed: from PIL import {alias.name}")
                    if alias.asname is not None:
                        _validate_identifier(alias.asname, "import alias")
            elif _is_module_allowed(module):
                for alias in node.names:
                    if alias.name == "*":
                        raise SandboxSecurityError(f"Wildcard import forbidden: {module}.*")
                    if alias.name.startswith("_"):
                        raise SandboxSecurityError(f"Private import forbidden: {module}.{alias.name}")
                    if alias.name in FORBIDDEN_NAMES or alias.name in FORBIDDEN_ATTR_CALLS:
                        raise SandboxSecurityError(f"Forbidden import attribute: {module}.{alias.name}")
                    if alias.asname is not None:
                        _validate_identifier(alias.asname, "import alias")
            else:
                raise SandboxSecurityError(f"Import not allowed: from {module} import ...")

        elif isinstance(node, ast.arg):
            _validate_identifier(node.arg, "argument name")

        elif isinstance(node, ast.keyword):
            if node.arg is not None:
                _validate_identifier(node.arg, "keyword argument")

        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise SandboxSecurityError(f"Dunder identifier forbidden: {node.id}")
            if node.id in FORBIDDEN_NAMES:
                raise SandboxSecurityError(f"Forbidden identifier: {node.id}")

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxSecurityError(f"Private/dunder attribute access forbidden: .{node.attr}")
            if node.attr in FORBIDDEN_NAMES:
                raise SandboxSecurityError(f"Forbidden module/name attribute access: .{node.attr}")
            if node.attr in FORBIDDEN_ATTR_CALLS:
                raise SandboxSecurityError(f"Forbidden attribute/IO call: .{node.attr}")
            if node.attr.startswith(("spawn", "exec", "popen")):
                raise SandboxSecurityError(f"Forbidden process execution attribute: .{node.attr}")

        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SandboxSecurityError(f"Statement forbidden: {type(node).__name__}")
