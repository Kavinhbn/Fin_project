"""Import first in a script: puts the repo root on sys.path so the script runs from a fresh
shell without setting PYTHONPATH."""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
