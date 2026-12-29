"""Repository hygiene that has bitten this project before."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shell_scripts_have_lf_line_endings() -> None:
    """A CRLF shell script fails on Linux ('set: pipefail: invalid option'); git hides it on Windows."""
    bad = [p.name for p in (ROOT / "cloud").glob("*.sh") if b"\r\n" in p.read_bytes()]
    assert not bad, f"CRLF line endings in {bad}: rewrite them with LF"
