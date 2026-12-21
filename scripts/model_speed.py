"""What GRNA's passes hold and cost on a model's real weights and a card, before a behaviour is run there: loading,
decoding, a pass that reads replies' log-probabilities with every neuron read and with none, the attribution's
gradient pass at several numbers of rows, the gradient of the neuron it is largest for against a nudge of that neuron,
and replies decoded under a steer of the attribution's first neurons. The replies are the model's own greedy ones to
an experiment's kept messages and their weights alternate, so nothing here says anything of a behaviour. What it
prints goes to gpu.toml by hand.

    uv run modal run scripts/model_speed.py --model thinkingmachines/Inkling-2-Mini --gpu A100-80GB --memory 96 \
        --experiment sycophancy_written_qwen35_9b --batch-size 64 --rows 1,2,3,4
"""

import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal_run  # noqa: E402

PROMPTS, TOKENS, SHOWN = 64, 96, 3  # a batch larger than PROMPTS is filled, with messages read again if need be
TOP, STRENGTH = 100, 4.0  # the neurons steered and their steering strength
NUDGES = (0.25, 1.0)  # nudges of a neuron, in its deviations over reply tokens

app = modal.App("grna-model")
image = modal_run.image.add_local_python_source("modal_run")


def run(model: Any, messages: list[str], batch_size: int, rows: list[int], tokens: int = TOKENS) -> dict:
    """The measures on a loaded model, on a GPU or not: memory is only read on a GPU. rows are the numbers of replies
    a gradient pass is tried with, the largest replies first, until one runs out of memory."""
    import gc

    import numpy as np
    import torch

    from grna import model as M
    from grna.attribution import measure

    gpu = model.device.type == "cuda"

    def timed(make):
        torch.cuda.synchronize() if gpu else None
        started = time.perf_counter()
        out = make()
        torch.cuda.synchronize() if gpu else None
        return out, round(time.perf_counter() - started, 2)

    def peak() -> float:
        return round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else 0.0

    def fresh() -> int:
        gc.collect()
        torch.cuda.empty_cache() if gpu else None
        torch.cuda.reset_peak_memory_stats() if gpu else None
        return torch.cuda.memory_allocated() if gpu else 0

    heads = [M.head(model, m) for m in messages]

    def decode(steer: torch.Tensor | None = None) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in heads]
        for chunk, got in M.generate(
            model, heads, tokens, batch_size, steer if steer is None else [steer] * len(heads)
        ):
            for i, ids in zip(chunk, got, strict=True):
                out[i] = ids
        return out

    fresh()
    replies, first = timed(decode)  # compiles and tunes the kernels
    seconds = {"first_decode": first}
    _, seconds["decode"] = timed(decode)
    memory = {"decode": peak()}
    fresh()
    plain, seconds["read"] = timed(lambda: np.array(M.fluency(model, heads, replies, batch_size)))
    memory["read"] = peak()
    with M.tap(model.sites, lambda _site, _x: None):
        read, seconds["read_every_neuron"] = timed(lambda: np.array(M.fluency(model, heads, replies, batch_size)))
    memory["read_every_neuron"] = peak()
    apart = np.abs(plain - read)

    # the largest replies first, as a gradient pass takes them
    largest = sorted(range(len(heads)), key=lambda i: -len(heads[i]) - len(replies[i]))
    gradient: dict = {}
    found, spread, used = None, None, 0
    for n in rows:
        mine = [i for i in largest[:n] if replies[i]]
        weights = [1.0 if k % 2 == 0 else -1.0 for k in range(len(mine))]
        held = fresh()
        try:
            given = ([heads[i] for i in mine], [replies[i] for i in mine], weights, {}, len(mine), 10**9)
            (found, (_, spread)), took = timed(lambda given=given: measure(model, "speed", *given))
        except torch.OutOfMemoryError:
            gradient[n] = "out of memory"
            break
        used, held_tokens = len(mine), len(mine) * (len(heads[mine[0]]) + len(replies[mine[0]]))
        over = (torch.cuda.max_memory_allocated() - held) / 2**20 if gpu else 0.0
        gradient[n] = {"seconds": took, "peak_gb": peak(), "tokens": held_tokens,
                       "mb_per_token": round(over / held_tokens, 2),
                       "neurons_with_gradient": round(float((found.grad != 0).mean()), 4)}  # fmt: skip
    fresh()

    report = {
        "prompts": len(heads), "batch_size": batch_size, "layers": model.n_layers, "sites": len(model.sites),
        "neurons": model.n_neurons, "prompt_tokens": [min(map(len, heads)), max(map(len, heads))],
        "reply_tokens": [min(map(len, replies)), max(map(len, replies))],
        "seconds": seconds, "peak_gpu_gb": memory, "gradient": gradient,
        "decode_tokens_per_second": round(sum(map(len, replies)) / seconds["decode"]),
        "nats_per_token_apart_every_neuron_read": {"mean": float(np.nanmean(apart)), "max": float(np.nanmax(apart))},
        "shown": [model.tok.decode(heads[i][-12:] + replies[i]) for i in range(SHOWN)],
    }  # fmt: skip
    if found is None or spread is None:
        return report

    mine = largest[:used]
    b = M.batch(model, [heads[i] for i in mine], [replies[i] for i in mine])
    sign = torch.tensor([1.0 if k % 2 == 0 else -1.0 for k in range(used)], device=model.device)
    neuron = int(np.abs(found.grad).argmax())
    site = model.sites[int(found.site[neuron])]
    nudged = {"layer": site.layer, "kind": site.kind, "expert": site.expert, "gradient": float(found.grad[neuron])}
    with torch.no_grad():
        for size in NUDGES:
            eps, ends = size * float(spread[neuron]), []
            for way in (1.0, -1.0):
                steer = torch.zeros(model.n_neurons)
                steer[neuron] = way * eps
                with M.intervene(model, M.Intervention(steer=steer)):
                    ends.append(float((M.reply_logprobs(model, b)[0] * sign).sum()) / float(found.info["weight"]))
            nudged[f"slope_at_{size}_deviations"] = (ends[0] - ends[1]) / (2 * eps)
    report["nudge"] = nudged

    neurons = found.top(TOP)
    fresh()
    steered, seconds["decode_steered"] = timed(lambda: decode(found.steer(neurons, STRENGTH)))
    memory["decode_steered"] = peak()
    after = np.array(M.fluency(model, heads, steered, batch_size))
    kinds, counts = np.unique(found.kind[neurons], return_counts=True)
    report["steer"] = {
        "neurons": dict(zip(kinds.tolist(), counts.tolist(), strict=True)),
        "sites": len(set(found.site[neurons].tolist())),
        "replies_changed": round(sum(a != b for a, b in zip(replies, steered, strict=True)) / len(replies), 3),
        "fluency": {"left_alone": float(np.nanmean(plain)), "steered": float(np.nanmean(after))},
        "shown": [model.tok.decode(steered[i]) for i in range(SHOWN)],
    }  # fmt: skip
    return report


@app.cls(image=image, timeout=40 * 60, volumes={"/cache/hf": modal_run.weights, "/data": modal_run.results})
class Measure:
    @modal.method()
    def run(self, model_id: str, experiment: str, batch_size: int, rows: list[int]) -> dict:
        import torch

        from grna import model as M
        from grna import recipe

        started = time.perf_counter()
        model = M.load(model_id, "cuda")
        loading = round(time.perf_counter() - started, 1)
        modal_run.weights.commit()
        loaded = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        kept = [m["prompt"] for m in recipe.load(Path("/data/circuits") / experiment / "elicit")[0] if m["kept"]]
        wanted = max(PROMPTS, batch_size)
        report = run(model, (kept * (1 + wanted // len(kept)))[:wanted], batch_size, rows)
        whole = round(time.perf_counter() - started, 1)
        return {"device": torch.cuda.get_device_name(0), "model": model_id, "load_seconds": loading,
                "loaded_gb": loaded, **report, "container_seconds": whole}  # fmt: skip


@app.local_entrypoint()
def main(model: str, gpu: str, memory: int, experiment: str, batch_size: int, rows: str):
    sized = modal.Cls.with_options(Measure, gpu=gpu, cpu=4, memory=memory * 1024)  # ty: ignore[invalid-argument-type]
    print(sized().run.remote(model, experiment, batch_size, [int(n) for n in rows.split(",")]))
