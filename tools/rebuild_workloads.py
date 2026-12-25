"""Reconstruct code, document, or deletion workloads from local pinned sources.

No network requests are made. A local tokenizer is required, but no model
weights are loaded. See tools/WORKLOADS.md for input layout and source licenses.
"""

import argparse
import hashlib
import json
from pathlib import Path


def verify_sources(kind: str, root: Path):
    manifest = json.loads(Path(__file__).with_name("workload_sources.json").read_text())
    expected = []
    if kind == "code":
        for source in manifest["code"]:
            expected.extend(
                (root / source["directory"] / f["file"], f["sha256"]) for f in source["files"]
            )
    else:
        for source in manifest["document_and_deletion"]:
            if "files" in source:
                expected.extend((root / f["destination"], f["sha256"]) for f in source["files"])
            elif kind == "doc":
                expected.append((root / source["destination"], source["sha256"]))
    for path, digest in expected:
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Missing or modified pinned input: " + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["code", "doc", "deletion"], required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", choices=["qwen4", "llama3"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_sources(args.kind, args.sources)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "code":
        from tools.workloads import code, specs
        from tools.workloads.io import MODELS

        code.ROOT = specs.ROOT = args.sources
        (code.ROOT / "datasets").mkdir(exist_ok=True)
        # The gold oracle uses a repository-local temporary directory.
        (Path(__file__).resolve().parents[1] / "outputs").mkdir(exist_ok=True)
        selected = code.audited_specs()
        pools = {
            directory: code.background(directory, tokenizer)
            for directory in sorted({s["source_directory"] for s in selected})
        }
        pending = {
            project: [s for s in selected if s["project"] == project]
            for project in sorted({s["project"] for s in selected})
        }
        rows = []
        while any(pending.values()):
            for project in sorted(pending):
                if pending[project]:
                    spec = pending[project].pop(0)
                    for target in (4096, 8192):
                        old, new, positions, units = code.context(
                            tokenizer, spec, target, pools[spec["source_directory"]]
                        )
                        row = code.finalize(tokenizer, spec, target, old, new, positions, units)
                        row["model"] = MODELS[args.model]
                        rows.append(row)
    else:
        from tools.workloads.document import w_code, w_doc

        rows = list(
            w_doc(tokenizer, args.sources, count=50)
            if args.kind == "doc"
            else w_code(tokenizer, args.sources, count=0, deletion_count=99)
        )
    with args.output.open("x") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            dict(cases=len(rows), sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
        )
    )


if __name__ == "__main__":
    main()
