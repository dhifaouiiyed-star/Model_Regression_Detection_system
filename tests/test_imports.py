from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def test_no_src_prefixed_imports():
    """`from src.mrds...` loads the package twice (two different Category classes).

    PyCharm adds these when `src` is not marked as Sources Root.
    """
    offenders = [
        str(path)
        for path in SRC.rglob("*.py")
        if "from src." in path.read_text(encoding="utf-8")
        or "import src." in path.read_text(encoding="utf-8")
    ]
    assert offenders == []
