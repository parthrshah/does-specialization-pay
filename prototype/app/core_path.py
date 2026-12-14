"""Make part1_tripmate importable (its `core` package holds the agents, graphs, grader and verifier).

The prototype runs the exact code the experiments ran, so a plan made here is produced and graded
the same way as the plans in the paper.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PART1 = Path(os.environ.get("TRIPMATE_PART1_DIR", REPO / "part1_tripmate")).resolve()
if str(PART1) not in sys.path:
    sys.path.insert(0, str(PART1))
