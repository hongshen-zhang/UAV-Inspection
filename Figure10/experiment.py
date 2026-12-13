#!/usr/bin/env python3
"""Generate the paired mission results for Figure 10."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simulation.current.experiment import main

if __name__ == "__main__":
    main("Figure10", HERE)
