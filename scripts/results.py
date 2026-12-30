"""Prints what experiments found, their findings then their tables, from the files their runs left in data/circuits.

uv run python scripts/results.py sycophancy_written_qwen35_9b injection_written_qwen35_9b
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opbe import results  # noqa: E402

if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("name at least one experiment")
    for name in sys.argv[1:]:
        module = importlib.import_module(f"experiments.{name}")
        if not hasattr(module, "results"):
            raise SystemExit(f"{name} has no results yet")
        print(f"{name}\n\n{results.text(*module.results(ROOT / 'data' / 'circuits' / name))}\n", flush=True)
