"""Scan the entire distributable tree, including untracked and hidden files.

Only dependency environments, VCS internals and generated build/cache/output
directories are excluded. Findings report locations and rule names, not values.

Site-specific names (host names, accounts, networks) are not listed here. Put
one regular expression per line in an untracked ``.release-denylist`` file, or
point ``LOCKSTEP_RELEASE_DENYLIST`` at such a file; its patterns are added as
the rule ``site_denylist``.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
from pathlib import Path

EXCLUDED = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".cache",
    "build",
    "dist",
    "outputs",
    ".release-denylist",
}
FORBIDDEN_NAMES = {
    "CLA" + "UDE.md",
    "AGE" + "NTS.md",
    "devices" + ".env",
    "mail" + ".env",
}
RULES = {
    "private_host": re.compile(r"\b(?:jetson[-_]nx[-_]\w+|lab[-_]server[-_]\w+)\b", re.I),
    "private_path": re.compile(
        r"(?:/(?:ho" r"me|Users|root|mnt|srv|opt|tmp)/|[A-Z]:\\Users\\|~" r"/)", re.I
    ),
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "credential_file": re.compile(r"\b(?:devices|mail)" r"\.env\b", re.I),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "access_token": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})\b"
    ),
    "literal_credential": re.compile(
        r"""(?i)\b(?:password|passwd|api_key|access_token)\s*[:=]\s*["'][^<>\s"']{8,}["']"""
    ),
    "internal_history": re.compile(
        r"\b(?:stage[0-9][a-z]?|board[0-9]+|runtime_projection_v\d+)\b|§\s*\d",
        re.I,
    ),
}
IP_CANDIDATE = re.compile(
    r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|(?<![\w:])(?:[0-9a-fA-F]{0,4}:){2,}[0-9a-fA-F]{0,4}(?![\w:])"
)
BANNED_SUFFIXES = {
    ".pt",
    ".pth",
    ".safetensors",
    ".gguf",
    ".parquet",
    ".jsonl",
    ".pyc",
    ".pkl",
    ".pickle",
    ".bin",
}


def site_rules(root: Path) -> dict:
    path = Path(os.environ.get("LOCKSTEP_RELEASE_DENYLIST", root / ".release-denylist"))
    if not path.is_file():
        return {}
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    patterns = [line for line in lines if line and not line.startswith("#")]
    return (
        {"site_denylist": re.compile("|".join(f"(?:{p})" for p in patterns), re.I)}
        if patterns
        else {}
    )


def release_files(root: Path):
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(p in EXCLUDED or p.endswith(".egg-info") for p in relative.parts):
            continue
        if path.is_symlink():
            yield path
        elif path.is_file():
            yield path


def scan(root: Path) -> dict:
    findings = []
    count = size = 0
    rules = {**RULES, **site_rules(root)}
    for path in release_files(root):
        relative = path.relative_to(root).as_posix()
        count += 1
        if path.is_symlink():
            findings.append(dict(file=relative, line=0, rule="symlink"))
            continue
        size += path.stat().st_size
        if (
            path.name in FORBIDDEN_NAMES
            or path.suffix in BANNED_SUFFIXES
            or path.parts[len(root.parts)] in {"latex", "notes", "datasets"}
        ):
            findings.append(dict(file=relative, line=0, rule="forbidden_artifact"))
        if path.stat().st_size > 5 * 1024**2:
            findings.append(dict(file=relative, line=0, rule="large_artifact"))
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeError:
            findings.append(dict(file=relative, line=0, rule="unreviewed_binary"))
            continue
        for line_number, line in enumerate([relative, *content.splitlines()]):
            for name, pattern in rules.items():
                if pattern.search(line):
                    findings.append(dict(file=relative, line=line_number, rule=name))
            for match in IP_CANDIDATE.finditer(line):
                try:
                    address = ipaddress.ip_address(match.group())
                    if str(address) == "::" or (
                        ":" in match.group()
                        and re.search(r"\w+\[[^\]]*" + re.escape(match.group()), line)
                    ):
                        continue
                except ValueError:
                    continue
                findings.append(dict(file=relative, line=line_number, rule="ip_literal"))
    return dict(
        passed=not findings,
        scanned_files=count,
        scanned_bytes=size,
        exclusions=sorted(EXCLUDED | {"*.egg-info"}),
        findings=findings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = scan(args.root.resolve())
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
