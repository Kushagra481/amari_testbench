"""Entry point. Runs the testbench straight from a checkout, without installation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from amari_testbench.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
