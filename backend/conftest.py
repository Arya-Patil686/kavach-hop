"""Make ``kavach`` importable when running the tests from a source checkout.

The package is normally installed with ``pip install -e backend``, but setuptools'
editable-install path hook does not always survive, and a contributor who has
merely cloned the repository should still be able to run ``pytest`` without
installing anything first. Putting this directory on ``sys.path`` costs nothing
and removes a whole class of "works on my machine" reports.
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
