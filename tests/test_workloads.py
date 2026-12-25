from tools.workloads.gold import execute, extract


def test_source_extraction_and_isolated_gold(tmp_path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 7\ndef plus(x):\n    return x + VALUE\n")
    units, imports, code = extract(source, ["plus"])
    result = execute(code, ["plus(2)"])
    assert result["answers"] == ["9"]
    assert result["seccomp"] and result["isolated"]
