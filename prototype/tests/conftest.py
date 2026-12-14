import os
import sys
from pathlib import Path

os.environ["TRIPMATE_MOCK"] = "1"          # fake LLM: tests never call a provider or spend money
os.environ.setdefault("TRIPMATE_RATE_PER_MIN", "1000")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
