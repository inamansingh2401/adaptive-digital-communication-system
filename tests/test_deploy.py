"""The app must start on a host that only installs requirements.txt."""

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_requirements_match_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    wanted = project["dependencies"] + project["optional-dependencies"]["app"]
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    assert sorted(x for x in lines if x and x[0] != "#") == sorted(wanted)


def test_app_finds_adcs_when_it_is_not_installed(tmp_path):
    # Blocking the editable finder and .pth entries leaves only what main.py adds.
    code = f"""
import sys
src = {str(ROOT / "src")!r}
sys.path = [p for p in sys.path if p != src]
sys.meta_path = [f for f in sys.meta_path if "editable" not in repr(f).lower()]
sys.path.insert(0, {str(ROOT / "app")!r})
try:
    import adcs
except ModuleNotFoundError:
    pass
else:
    raise SystemExit("adcs was still importable, so this test proves nothing")
import main
import adcs
assert adcs.__file__.startswith(src)
"""
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
