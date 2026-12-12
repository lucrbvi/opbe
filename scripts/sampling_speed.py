"""Times Tinker sampling the model studied on the kept prompts of an elicitation, as the recipe asks it, to compare
with Modal's generation in gpu.toml.

    uv run python scripts/sampling_speed.py sycophancy_written_qwen35_9b 64
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_circuits import llm, recipe  # noqa: E402

name, count = sys.argv[1], int(sys.argv[2])
e = recipe.Experiment(name=name)
rows = json.loads((recipe.OUT / name / recipe.ELICITED).read_text())["prompts"]
prompts = [r["prompt"] for r in rows if r["kept"]][:count]
studied = llm.Studied(e.model)
started = time.perf_counter()
sampled = sum(len(r) for rows in studied.sample(prompts, e.samples, e.max_tokens, e.temperature) for r in rows)
seconds = time.perf_counter() - started
print(json.dumps({"replies": len(prompts) * e.samples, "sampled_tokens": sampled, "seconds": round(seconds, 1),
                  "tokens_per_second": round(sampled / seconds), "usd": llm.SPENT[e.model]}))  # fmt: skip
