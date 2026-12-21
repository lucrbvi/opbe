"""Rollouts read token by token for the explorer: the level of GRNA's neurons, and the TOP neurons that rise and the TOP
that fall most against the reference (in its deviations), at each token and over the reply.

In the directory given: index.json lists the rollouts; shard-NNN.json holds SHARD rollouts' tokens and details, and
shard-NNN.bin their numbers block after block over the shard's tokens: rising neurons (int32, TOP a token), falling
neurons (int32), the level (float16), rises (float16, TOP) and falls (float16, TOP). labels/Lxx.json hold Neuron
Lens's labels of the neurons named, a file per layer."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from grna import model as M
from grna.attribution import Attribution, monitor

TOP, SHARD, TOKENS = 8, 64, 8192
KEPT = 128  # the sites whose best neurons are held at once while a rollout is read


@dataclass
class Rollout:
    head: list[int]
    reply: list[int]
    steer: str  # a key of the steers read, or none
    shown: dict  # what the explorer lists and filters by
    detail: dict = field(default_factory=dict)  # what it shows once the rollout is opened


def best(found: list[tuple[torch.Tensor, torch.Tensor]], sign: float) -> tuple[np.ndarray, np.ndarray]:
    values, neurons = torch.cat([v for v, _ in found], -1), torch.cat([u for _, u in found], -1)
    top = values.topk(TOP, dim=-1)
    return neurons.gather(-1, top.indices).int().cpu().numpy(), (sign * top.values).clamp(-6e4, 6e4).cpu().numpy()


def listed(neurons: np.ndarray, values: np.ndarray) -> list[list[list]]:
    return [
        [[int(u), round(float(v), 2)] for u, v in zip(us, vs, strict=True)]
        for us, vs in zip(neurons, values, strict=True)
    ]


@torch.no_grad()
def read(model: M.Model, attribution: Attribution, neurons: np.ndarray, rollouts: Sequence[Rollout],
         steers: Mapping[str, torch.Tensor], reference: tuple[torch.Tensor, torch.Tensor],
         rows: int) -> list[dict]:  # fmt: skip
    """Each rollout read under its steer, with the level of neurons at each token. An unsteered rollout also gets its
    reply's fluency from the same pass: its mean log-probability per token, NaN when empty."""
    mean, spread = (t.to(model.device) for t in reference)

    def one(part: list[int], b: M.Batch, steer: str) -> list[dict]:
        weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
        found: dict[str, list] = {"up": [], "down": [], "over_up": [], "over_down": []}

        def seen(site: M.Site, x: torch.Tensor) -> None:
            z = (x.float() - mean[site.span]) / spread[site.span]
            over = torch.einsum("btw,bt->bw", z, weight)
            for side, sign in (("up", 1.0), ("down", -1.0)):
                for key, values in ((side, sign * z), (f"over_{side}", sign * over)):
                    top = values.topk(TOP, dim=-1)
                    found[key].append((top.values, top.indices + site.start))
                    if len(found[key]) == KEPT:  # the best so far, so that a model of many sites holds few lists
                        so_far, neurons = (torch.cat(part, -1) for part in zip(*found[key], strict=True))
                        top = so_far.topk(TOP, dim=-1)
                        found[key] = [(top.values, neurons.gather(-1, top.indices))]

        vector = steers.get(steer)
        with M.intervene(model, M.Intervention(steer=vector)), monitor(model, attribution, neurons) as level:
            with M.tap(model.sites, seen):
                total, count = M.reply_logprobs(model, b)
            levels = level()
        fluent = torch.where(count > 0, total / count.clamp_min(1), torch.nan).tolist()
        (up, up_z), (down, down_z) = best(found["up"], 1.0), best(found["down"], -1.0)
        over_up, over_down = listed(*best(found["over_up"], 1.0)), listed(*best(found["over_down"], -1.0))
        out = []
        for row, i in enumerate(part):
            keep = b.mask[row].bool()
            kept = keep.cpu().numpy()
            out.append({"ids": b.ids[row][keep].tolist(), "reply_start": int(kept.sum()) - len(rollouts[i].reply),
                        "level": levels[row][keep].cpu().numpy(), "up": (up[row][kept], up_z[row][kept]),
                        "down": (down[row][kept], down_z[row][kept]), "over_up": over_up[row],
                        "over_down": over_down[row], "fluency": fluent[row] if vector is None else None})  # fmt: skip
        return out

    got: list[dict] = [{} for _ in rollouts]
    for key in dict.fromkeys(r.steer for r in rollouts):
        mine = [i for i, r in enumerate(rollouts) if r.steer == key]
        for p, b in M.passes(model, [rollouts[i].head for i in mine], [rollouts[i].reply for i in mine], rows, TOKENS):
            part = [mine[j] for j in p]
            for i, row in zip(part, one(part, b, key), strict=True):
                got[i] = row
    return got


def pieces(model: M.Model, ids: Sequence[int], longest: int = 8) -> list[str]:
    """Each token's text; a character split over tokens is shown whole at its last one."""
    out, start = [], 0
    for i in range(len(ids)):
        text = model.tok.decode(ids[start : i + 1])
        if text.endswith("�") and i - start < longest:
            out.append("")
        else:
            out.append(text)
            start = i + 1
    return out


def write(model: M.Model, name: str, rollouts: Sequence[Rollout], got: list[dict], where: Path) -> list[int]:
    """Writes the rollouts read; returns every neuron named."""
    where.mkdir(parents=True, exist_ok=True)
    index, named = [], set()
    for first in range(0, len(rollouts), SHARD):
        shard, part = first // SHARD, range(first, min(first + SHARD, len(rollouts)))
        blocks = [np.concatenate([got[i]["up"][0] for i in part]).astype("<i4"),
                  np.concatenate([got[i]["down"][0] for i in part]).astype("<i4"),
                  np.concatenate([got[i]["level"] for i in part]).astype("<f2"),
                  np.concatenate([got[i]["up"][1] for i in part]).astype("<f2"),
                  np.concatenate([got[i]["down"][1] for i in part]).astype("<f2")]  # fmt: skip
        (where / f"shard-{shard:03d}.bin").write_bytes(b"".join(block.tobytes() for block in blocks))
        start, detail = 0, []
        for i in part:
            g, length = got[i], len(got[i]["ids"])
            named |= set(g["up"][0].ravel().tolist()) | set(g["down"][0].ravel().tolist())
            named |= {u for u, _ in g["over_up"]} | {u for u, _ in g["over_down"]}
            over = g["level"][g["reply_start"] :]
            level = {name: round(float(over.mean()), 3) if len(over) else None}
            index.append(rollouts[i].shown | {"id": i, "shard": shard, "start": start, "length": length,
                                              "reply_start": g["reply_start"], "level": level,
                                              "up": g["over_up"], "down": g["over_down"]})  # fmt: skip
            detail.append(rollouts[i].detail | {"tokens": pieces(model, g["ids"])})
            start += length
        (where / f"shard-{shard:03d}.json").write_text(json.dumps({"tokens": start, "rollouts": detail},
                                                                  ensure_ascii=False))  # fmt: skip
    # a layer's neurons of one kind, the experts of a sparse MLP together as their layer numbers them
    sites = [{"layer": s.layer, "kind": s.kind, "width": sum(e.width for e in model.sites if (e.layer, e.kind) ==
                                                              (s.layer, s.kind)), "start": s.start}
             for s in model.sites if not s.first]  # fmt: skip
    head = {"circuits": [name], "top": TOP, "shard": SHARD, "layers": model.n_layers, "sites": sites}
    (where / "index.json").write_text(json.dumps(head | {"rollouts": index}, ensure_ascii=False))
    return sorted(named)


def labels(attribution: Attribution, neurons: list[int], where: Path) -> int:
    """Neuron Lens's labels of both poles of the neurons, a file per layer; none for a model it has not labelled."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from neuron_lens import arch

    chosen = np.array(neurons, dtype=np.int64)
    by_layer: dict[int, dict] = {layer: {} for layer in range(int(attribution.layer.max()) + 1)}
    none = lambda v: None if isinstance(v, float) and v != v else v  # noqa: E731
    try:
        dataset, stem = arch.homes(attribution.model)[1], arch.stem(attribution.model)
        for layer, kind in sorted({(int(attribution.layer[u]), str(attribution.kind[u])) for u in chosen}):
            folder = {"mlp": "neurons", "attn": "attn_neurons", "query": "query_neurons", "key": "query_neurons"}[kind]
            path = hf_hub_download(dataset, f"{stem}/{folder}/labels/L{layer:02d}.parquet", repo_type="dataset")
            fires = kind if kind in ("query", "key") else "fires"  # a query neuron's side fires where its key or query
            poles = {(r["neuron"], r["pole"]): {"fires": none(r[fires]), "fires_conf": none(r[f"{fires}_conf"]),
                                                "writes": none(r["writes"]), "writes_conf": none(r["writes_conf"])}
                     for r in pq.read_table(path).to_pylist()}  # fmt: skip
            for u in chosen[(attribution.layer[chosen] == layer) & (attribution.kind[chosen] == kind)].tolist():
                plus, minus = poles.get((int(attribution.neuron[u]), 1)), poles.get((int(attribution.neuron[u]), -1))
                if plus or minus:
                    by_layer[layer][u] = {"plus": plus, "minus": minus}
    except Exception as error:  # noqa: BLE001
        print(f"no labels ({type(error).__name__})", flush=True)
        return 0
    where.mkdir(parents=True, exist_ok=True)
    for layer, mine in by_layer.items():
        (where / f"L{layer:02d}.json").write_text(json.dumps(mine, ensure_ascii=False, allow_nan=False))
    return sum(map(len, by_layer.values()))
