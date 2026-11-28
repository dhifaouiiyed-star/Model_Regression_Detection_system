"""Where the project files (mrds.yaml, prompts/, golden/) live.

Resolution order:
1. MRDS_HOME environment variable (Docker sets it to /app).
2. The current directory, if it looks like a project (has mrds.yaml or prompts/).
3. The source checkout this package was imported from (editable installs).
4. The current directory.

Path(__file__).parents[2] alone only works for editable installs: after a normal
`pip install .` the code lives in site-packages and parents[2] points into Python.
"""

import os
from pathlib import Path

_SOURCE_CHECKOUT = Path(__file__).resolve().parents[2]


def _looks_like_project(path: Path) -> bool:
    return (path / "mrds.yaml").is_file() or (path / "prompts").is_dir()


def project_root() -> Path:
    env = os.getenv("MRDS_HOME")
    if env:
        return Path(env).resolve()
    cwd = Path.cwd()
    if _looks_like_project(cwd):
        return cwd
    if _looks_like_project(_SOURCE_CHECKOUT):
        return _SOURCE_CHECKOUT
    return cwd


PROJECT_ROOT = project_root()
