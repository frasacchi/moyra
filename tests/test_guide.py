"""The guide (docs/moyra_guide) quotes code of the repository with notes at its side: every quoted passage, annotated line, function and test named there has to exist."""
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("pygments")
GUIDE = pathlib.Path(__file__).parents[1] / "docs" / "moyra_guide"


def test_quoted_code_exists():
    r = subprocess.run([sys.executable, str(GUIDE / "listings.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, "change the note in docs/moyra_guide/notes.py:\n" + r.stderr[-3000:]


def test_functions_and_tests_of_the_reference_table_exist():
    sys.path.insert(0, str(GUIDE))
    try:
        from notes import EQUATIONS
    finally:
        sys.path.pop(0)
    root = GUIDE.parents[1]
    for _, what, function, file, test, test_file in EQUATIONS:
        assert f"def {function}(" in (root / file).read_text(encoding="utf-8"), what
        assert f"def {test}(" in (root / test_file).read_text(encoding="utf-8"), what
