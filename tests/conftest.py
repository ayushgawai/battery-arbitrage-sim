"""Pytest configuration -- add src/ to sys.path for development installs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
