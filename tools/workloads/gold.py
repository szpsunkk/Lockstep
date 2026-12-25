"""Workload reconstruction from separately obtained source files."""

import argparse
import ast
import builtins
import copy
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

STDLIB = {
    "re",
    "math",
    "string",
    "unicodedata",
    "collections",
    "collections.abc",
    "typing",
    "json",
    "html",
    "html.entities",
    "reprlib",
    "statistics",
    "functools",
    "itertools",
    "fnmatch",
    "dataclasses",
    "enum",
    "abc",
}
SAFE_BUILTINS = "abs all any bin bool bytes callable chr dict divmod enumerate filter float format frozenset hash hex int isinstance issubclass iter len list map max min next object ord pow property range repr reversed round set slice sorted staticmethod classmethod str sum super tuple type zip Exception ValueError TypeError KeyError IndexError AttributeError RuntimeError LookupError ArithmeticError OverflowError StopIteration NotImplementedError".split()
FORBIDDEN_NAMES = {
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
    "__import__",
}
FORBIDDEN_ATTRIBUTES = {
    "open",
    "read",
    "write",
    "read_text",
    "write_text",
    "load",
    "dump",
    "system",
    "popen",
    "spawn",
    "fork",
    "connect",
    "socket",
    "send",
    "request",
    "now",
    "today",
    "time",
    "random",
    "seed",
    "sleep",
    "unlink",
    "remove",
    "mkdir",
    "rmdir",
    "chdir",
}


def top_units(path):
    text = Path(path).read_text()
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    units, imports = ({}, {})
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                imports[name] = node
            continue
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names = [node.name]
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [target.id for target in targets if isinstance(target, ast.Name)]
            start = node.lineno
        else:
            continue
        source = "".join(lines[start - 1 : node.end_lineno])
        for name in names:
            units[name] = dict(
                name=name, start=start, stop=node.end_lineno, source=source, node=node
            )
    return (units, imports)


def extract(path, names):
    """Closure over same-module definitions and referenced stdlib bindings."""
    units, imports = top_units(path)
    selected, needed_imports = (set(), {})

    def visit(name):
        if name in selected or name not in units:
            return
        selected.add(name)
        node = copy.deepcopy(units[name]["node"])
        for child in ast.walk(node):
            if isinstance(child, ast.arg):
                child.annotation = None
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                child.returns = None
            if isinstance(child, ast.AnnAssign):
                child.annotation = ast.Constant(value="annotation")
        for child in ast.walk(node):
            if not isinstance(child, ast.Name) or not isinstance(child.ctx, ast.Load):
                continue
            if child.id in units:
                visit(child.id)
            elif child.id in imports:
                imp = imports[child.id]
                modules = (
                    [a.name for a in imp.names] if isinstance(imp, ast.Import) else [imp.module]
                )
                if not all((m in STDLIB for m in modules)):
                    raise ValueError("Non-allowlisted dependency: " + str(modules))
                needed_imports[imp.lineno] = ast.get_source_segment(Path(path).read_text(), imp)

    for name in names:
        if name not in units:
            raise KeyError(name)
        visit(name)
    unique = {units[name]["start"]: units[name] for name in selected}
    chosen = [unique[k] for k in sorted(unique)]
    code = (
        "from __future__ import annotations\n"
        + "\n".join(needed_imports.values())
        + "\n"
        + "\n".join((unit["source"] for unit in chosen))
    )
    validate_ast(code)
    return (chosen, list(needed_imports.values()), code)


def validate_ast(code):
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            )
            if not all((m in STDLIB or m == "__future__" for m in modules)):
                raise ValueError("Forbidden import")
        if isinstance(node, ast.Name) and (
            node.id in FORBIDDEN_NAMES
            or (node.id.startswith("__") and node.id not in ("__name__",))
        ):
            raise ValueError("Forbidden name: " + node.id)
        if isinstance(node, ast.Attribute) and (
            node.attr in FORBIDDEN_ATTRIBUTES
            or (node.attr.startswith("__") and node.attr not in ("__name__",))
        ):
            raise ValueError("Forbidden attribute: " + node.attr)
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise ValueError("Forbidden stateful/async construct")


def execute(code, expressions, expected_exceptions=False):
    validate_ast(code)
    for expression in expressions:
        validate_ast(expression)
    payload = dict(code=code, expressions=expressions, expected_exceptions=expected_exceptions)
    with tempfile.TemporaryDirectory(
        prefix="gold_", dir=Path(__file__).resolve().parents[2] / "outputs"
    ) as directory:
        proc = subprocess.run(
            [__import__("sys").executable, "-I", str(Path(__file__).resolve()), "--child"],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            cwd=directory,
            timeout=8,
            env={"LANG": "C.UTF-8"},
        )
    if proc.returncode:
        raise RuntimeError("Gold oracle failed: " + proc.stderr[-2000:])
    result = json.loads(proc.stdout)
    result["code_sha256"] = hashlib.sha256(code.encode()).hexdigest()
    return result


def syscall_filter():
    """Default-deny seccomp: no pathname, network, process, or clock syscalls."""
    import ctypes

    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    context = lib.seccomp_init(327680 | 1)
    if not context:
        raise RuntimeError("seccomp_init failed")
    allowed = "read write close fstat newfstatat lseek mmap mprotect munmap brk rt_sigaction rt_sigprocmask rt_sigreturn futex sched_yield getpid gettid exit exit_group sigaltstack madvise ioctl".split()
    for name in allowed:
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and lib.seccomp_rule_add(context, 2147418112, number, 0):
            raise RuntimeError("seccomp rule failed")
    if lib.seccomp_load(context):
        raise RuntimeError("seccomp_load failed")
    lib.seccomp_release(context)


def child():
    import importlib
    import resource
    import sys
    import types

    payload = json.load(sys.stdin)
    validate_ast(payload["code"])
    compiled = compile(payload["code"], "<selected-source>", "exec")
    expressions = [compile(x, "<question>", "eval") for x in payload["expressions"]]
    modules = {name: importlib.import_module(name) for name in sorted(STDLIB)}
    modules["__future__"] = importlib.import_module("__future__")
    safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    safe["__build_class__"] = builtins.__build_class__

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in modules:
            raise ImportError("Only preloaded standard-library modules are allowed")
        return modules[name] if fromlist else modules[name.split(".")[0]]

    safe["__import__"] = safe_import
    module = types.ModuleType("selected_source")
    sys.modules[module.__name__] = module
    namespace = module.__dict__
    namespace["__builtins__"] = safe
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    syscall_filter()
    exec(compiled, namespace)
    answers, types_out = ([], [])
    for expression in expressions:
        try:
            value = eval(expression, namespace)
            assert isinstance(value, (str, int, float, bool, type(None))), "Answers must be scalar"
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
            LookupError,
            ArithmeticError,
        ) as exc:
            if not payload["expected_exceptions"]:
                raise
            value = type(exc).__name__
        answers.append(str(value))
        types_out.append(type(value).__name__)
    print(
        json.dumps(
            dict(
                answers=answers,
                types=types_out,
                seccomp=True,
                isolated=sys.flags.isolated,
                python=sys.version.split()[0],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    if parser.parse_args().child:
        child()
