"""Says how an attribution's score, each neuron's difference times its gradient, is spread over the model's neurons:
what its highest and its lowest neurons sum to, in nats, and how many of its first 1,000 neurons are attention neurons;
with two attributions, how many first neurons they share.

    uv run python scripts/attribution_tails.py sycophancy_written_qwen35_9b injection_written_qwen35_9b
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grna import recipe  # noqa: E402
from grna.attribution import Attribution  # noqa: E402

SIZES = (10, 100, 1000, 10000)
attributions = {name: Attribution.load(recipe.OUT / name / "circuit.parquet") for name in sys.argv[1:]}
for name, c in attributions.items():
    ranked, first = np.sort(c.delta * c.grad), c.top(1000)
    print(json.dumps({"experiment": name, "neurons": len(ranked), "every_neuron": round(float(ranked.sum()), 3),
                      "highest": {k: round(float(ranked[-k:].sum()), 3) for k in SIZES},
                      "lowest": {k: round(float(ranked[:k].sum()), 3) for k in SIZES},
                      "attention_among_first_1000": round(float((c.kind[first] == "attn").mean()), 3),
                      "attention_among_neurons": round(float((c.kind == "attn").mean()), 3)}))  # fmt: skip
if len(attributions) == 2:
    a, b = attributions.values()
    print(json.dumps({"shared_first": {k: len(set(a.top(k).tolist()) & set(b.top(k).tolist())) for k in SIZES},
                      "by_chance": {k: round(k * k / len(a.on), 1) for k in SIZES}}))  # fmt: skip
