"""Locations shared by editable checkouts and unpacked wheel installations."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
# Editable installs retain src/sidrec; wheels place all three packages side by side.
ROOT = PACKAGE_DIR.parent
if ROOT.name == "src" and (ROOT.parent / "pyproject.toml").is_file():
    ROOT = ROOT.parent


def shared_sources() -> dict[str, Path]:
    """Keep source-report keys identical across checkout and wheel layouts."""
    return {
        "src/sidrec/" + path.relative_to(PACKAGE_DIR).as_posix(): path
        for path in sorted(PACKAGE_DIR.rglob("*.py"))
    }
