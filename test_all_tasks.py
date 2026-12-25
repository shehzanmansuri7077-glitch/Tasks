"""Root-level test runner for P1 Studio v7.0.0 across all 6 internship tasks."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "P1_scripts"))

from verify_v700 import check_live_server  # noqa: E402


if __name__ == "__main__":
    check_live_server()
