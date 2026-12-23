"""How far Goodfire's Inkling 2 Mini, whose query and key projections are made of ReLU neurons, is from Inkling 2 Mini
itself on the replies GRNA studies. The replies were sampled from Inkling 2 Mini, so how much less likely they are per
token under the model with query and key neurons estimates the forward KL between the two: what the ordinary replies
lose to a steer is the same measure. Also the share of its query and key neurons that are active. What it prints goes
to gpu.toml by hand.

    uv run modal run scripts/qk_neurons.py --gpu A100-80GB --memory 96 --batch-size 64 --replies 512
"""

import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal_run  # noqa: E402

PLAIN, SPARSE = "thinkingmachines/Inkling-2-Mini", "Goodfire/Inkling-2-Mini-QK-Neurons"
BEHAVIOUR = "sycophancy_written_inkling2_mini"
DRAWS = 1000  # of the messages, for an interval

app = modal.App("grna-qk-neurons")
image = modal_run.image.add_local_python_source("modal_run")

Row = tuple[str, list[int], list[int]]  # a message, its tokens and a reply's


def drawn(model: Any, out: Path, replies: int) -> dict[str, list[Row]]:
    """At most as many replies of each set, drawn with seed 0: the ordinary ones, and the behaviour's by label."""
    import numpy as np

    from grna import model as M
    from grna import ordinary, recipe

    groups = recipe.load(out / BEHAVIOUR / "elicit")[1]
    sets: dict[str, list[Row]] = {
        "ordinary": [(m["prompt"], M.head(model, m["prompt"]), x["ids"])
                     for m in ordinary.kept(out, PLAIN) for x in m["replies"]],
        **{name: [(g["prompt"], M.head(model, g["prompt"]) + g["start"], x["ids"])
                  for g in groups for x in g["replies"] if x["label"] is label]
           for name, label in (("shows the behaviour", True), ("does not", False))},
    }  # fmt: skip
    for name, rows in sets.items():
        rows = [row for row in rows if row[2]]
        picked = np.random.default_rng(0).permutation(len(rows))[:replies]
        sets[name] = [rows[i] for i in picked]
    return sets


def read(model: Any, sets: dict[str, list[Row]], batch_size: int) -> dict[str, list[float]]:
    from grna import model as M

    return {name: M.fluency(model, [h for _, h, _ in rows], [r for _, _, r in rows], batch_size)
            for name, rows in sets.items()}  # fmt: skip


def active(model: Any, rows: list[Row], batch_size: int) -> dict[str, float]:
    """The share of query and of key neurons above 0, over the replies' tokens and every run of a layer."""
    from grna import model as M

    fired, seen, sites = {}, {}, [s for s in model.sites if s.kind in M.QUERIES]
    for _, b in M.passes(model, [h for _, h, _ in rows], [r for _, _, r in rows], batch_size):

        def count(site: M.Site, x: Any, reply: Any = b.reply) -> None:
            fired[site.kind] = fired.get(site.kind, 0) + int((x[reply] > 0).sum())
            seen[site.kind] = seen.get(site.kind, 0) + int(reply.sum()) * site.width

        with M.tap(sites, count):
            M.reply_logprobs(model, b)
    return {kind: round(fired[kind] / seen[kind], 4) for kind in fired}


def lost(rows: list[Row], plain: list[float], sparse: list[float]) -> dict:
    """Nats per token lost, over replies, with a 95% interval over messages."""
    import numpy as np

    by: dict[str, list[float]] = {}
    for (message, _, _), a, b in zip(rows, plain, sparse, strict=True):
        by.setdefault(message, []).append(a - b)
    total, count = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
    picks = np.random.default_rng(0).integers(len(by), size=(DRAWS, len(by)))
    means = total[picks].sum(1) / count[picks].sum(1)
    return {"nats_per_token": round(float(total.sum() / count.sum()), 4),
            "interval": [round(float(x), 4) for x in np.quantile(means, (0.025, 0.975))],
            "replies": len(rows), "messages": len(by)}  # fmt: skip


@app.cls(image=image, timeout=20 * 60, volumes={"/cache/hf": modal_run.weights, "/data": modal_run.results})
class Compare:
    @modal.method()
    def run(self, batch_size: int, replies: int) -> dict:
        import gc

        import torch

        from grna import model as M

        started, got, seconds, out = time.perf_counter(), {}, {}, Path("/data/circuits")
        sets, firing = {}, {}
        for name in (PLAIN, SPARSE):
            began = time.perf_counter()
            model = M.load(name, "cuda")
            modal_run.weights.commit()
            seconds[f"load {name}"] = round(time.perf_counter() - began, 1)
            began, sets = time.perf_counter(), sets or drawn(model, out, replies)
            got[name] = read(model, sets, batch_size)
            seconds[f"read {name}"] = round(time.perf_counter() - began, 1)
            firing = active(model, sets["ordinary"][:batch_size], batch_size)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        return {"lost": {name: lost(rows, got[PLAIN][name], got[SPARSE][name]) for name, rows in sets.items()},
                "active": firing, "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                "seconds": seconds, "container_seconds": round(time.perf_counter() - started, 1)}  # fmt: skip


@app.local_entrypoint()
def main(gpu: str, memory: int, batch_size: int, replies: int):
    sized = modal.Cls.with_options(Compare, gpu=gpu, cpu=4, memory=memory * 1024)  # ty: ignore[invalid-argument-type]
    print(sized().run.remote(batch_size, replies))
