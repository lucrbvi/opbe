"""Says how a circuit's score, each unit's difference times its gradient, is spread over the model's units: what
its highest and its lowest units sum to, in nats, and how many of its first 1,000 units are attention units; with
two circuits, how many first units they share.

    uv run python scripts/circuit_tails.py sycophancy_written_qwen35_9b injection_written_qwen35_9b
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_circuits import recipe  # noqa: E402
from neural_circuits.circuit import Circuit  # noqa: E402

SIZES = (10, 100, 1000, 10000)
circuits = {name: Circuit.load(recipe.OUT / name / "circuit.parquet") for name in sys.argv[1:]}
for name, c in circuits.items():
    ranked, first = np.sort(c.delta * c.grad), c.top(1000)
    print(json.dumps({"circuit": name, "units": len(ranked), "every_unit": round(float(ranked.sum()), 3),
                      "highest": {k: round(float(ranked[-k:].sum()), 3) for k in SIZES},
                      "lowest": {k: round(float(ranked[:k].sum()), 3) for k in SIZES},
                      "attention_among_first_1000": round(float((c.kind[first] == "attn").mean()), 3),
                      "attention_among_units": round(float((c.kind == "attn").mean()), 3)}))  # fmt: skip
if len(circuits) == 2:
    a, b = circuits.values()
    print(json.dumps({"shared_first": {k: len(set(a.top(k).tolist()) & set(b.top(k).tolist())) for k in SIZES},
                      "by_chance": {k: round(k * k / len(a.on), 1) for k in SIZES}}))  # fmt: skip
