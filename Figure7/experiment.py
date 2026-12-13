#!/usr/bin/env python3
"""Run 300 paired missions per ablation and budget setting.

Point 0 uses 1800 s and 360 kJ. Point 1 reduces the time budget to 1200 s.
Point 2 reduces the energy budget to 240 kJ.
"""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simulation.current.experiment import main

if __name__ == "__main__":
    main("Figure7", HERE)
