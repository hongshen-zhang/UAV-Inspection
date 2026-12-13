#!/usr/bin/env python3
"""Run the frequency sweep for panel a. Use --detail for the fine grid in panel b."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simulation.current.experiment import main

if __name__ == "__main__":
    if "--detail" in sys.argv:
        sys.argv.remove("--detail")
        if "--output-dir" not in sys.argv and not any(t.startswith("--output-dir=") for t in sys.argv):
            sys.argv.extend(["--output-dir", str(HERE / "data" / "detail")])
        main("Figure11b", HERE)
    else:
        main("Figure11", HERE)
