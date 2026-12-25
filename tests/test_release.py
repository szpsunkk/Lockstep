from pathlib import Path

import pytest

from tools.check_release import scan


@pytest.mark.parametrize(
    "value",
    [
        "192." + "168." + "55.31",
        "fe80" + ":" + ":abcd",
        "lab-" + "server-999",
        "jetson-" + "nx-09",
        "/ho" + "me/person/file",
        "person" + "@private.invalid",
        'password="' + "dummy-only-value" + '"',
        "devices" + ".env",
    ],
)
def test_scanner_rejects_identifiers(tmp_path, value):
    (tmp_path / "sample.txt").write_text(value)
    assert not scan(tmp_path)["passed"]


def test_scanner_covers_hidden_untracked_and_symlink(tmp_path):
    (tmp_path / ".hidden").write_text("192." + "168." + "55.31")
    (tmp_path / "link").symlink_to(tmp_path / ".hidden")
    result = scan(tmp_path)
    assert {r["rule"] for r in result["findings"]} >= {"ip_literal", "symlink"}


def test_full_tree_clean():
    result = scan(Path(__file__).resolve().parents[1])
    assert result["passed"], result["findings"]
