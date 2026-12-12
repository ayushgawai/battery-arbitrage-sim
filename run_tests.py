import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pytest
args = [str(Path(__file__).resolve().parent / "tests"), "-v", "--tb=short"]
sys.exit(pytest.main(args))
