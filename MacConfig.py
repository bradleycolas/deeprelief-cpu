#!/usr/bin/env python3
"""macOS setup for DeepRelief CPU. Standard library only.

    python3 MacConfig.py                    depth maps and the quality chain
    python3 MacConfig.py --with distance    also distances in meters

Re-running is safe: finished steps are skipped.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))

from setup_project import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
