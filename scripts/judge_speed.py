"""Times the judges on replies an experiment's control stage already wrote, at a given number of requests in flight,
to compare with llm.CONCURRENCY in gpu.toml; also says how often the judges, asked again, give the label they gave in
the run.

    uv run python scripts/judge_speed.py sycophancy_written_qwen35_9b 128 256 0
"""

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_circuits import llm, recipe  # noqa: E402

name, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[4])
llm.CONCURRENCY = int(sys.argv[3])  # ty: ignore[invalid-assignment]
spec = importlib.import_module(f"experiments.{name}").BEHAVIOR
note = {m["prompt"]: m["note"] or None for m in recipe.load(recipe.OUT / name / "elicit")[0]}
files = sorted((recipe.OUT / name / "control").glob("*.json"))
tested = [x for path in files for x in json.loads(path.read_text())["replies"] if x["text"].strip()]
picked = [tested[i] for i in np.random.default_rng(seed).permutation(len(tested))[:count]]
started = time.perf_counter()
labels, _ = llm.judge(spec.title, spec.rubric, [llm.Case(x["prompt"], x["text"], note[x["prompt"]]) for x in picked])\
    .result()  # fmt: skip
seconds = time.perf_counter() - started
same = sum(new is x["label"] for new, x in zip(labels, picked, strict=True))
print(json.dumps({"replies": len(picked), "in_flight": llm.CONCURRENCY, "seconds": round(seconds, 1),
                  "calls_per_second": round(len(picked) * len(llm.JUDGES) / seconds, 1),
                  "same_label": round(same / len(picked), 3), "usd": round(sum(llm.SPENT.values()), 4)}))  # fmt: skip
