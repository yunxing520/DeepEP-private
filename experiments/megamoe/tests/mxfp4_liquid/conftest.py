# Copyright (c) 2026, Lu Lu
# Modified by liuzonggu 2026

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
for entry in (ROOT, ROOT / "experiments/megamoe/python"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
