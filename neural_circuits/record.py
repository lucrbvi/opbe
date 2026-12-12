"""Rollouts read token by token for the explorer: the circuits' levels, and the TOP units that rise and the TOP that
fall most against the reference (in its deviations), at each token and over the reply.

In the directory given: index.json lists the rollouts; shard-NNN.json holds SHARD rollouts' tokens and details, and
shard-NNN.bin their numbers token by token, block after block over the shard's tokens: rising units (int32, TOP a
token), falling units (int32), levels (float16, one per circuit), rises (float16, TOP) and falls (float16, TOP).
labels/Lxx.json hold Neuron Lens's labels of the units named, a file per layer."""

import json
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from neural_circuits import model as M
from neural_circuits.circuit import Circuit, monitor

TOP, SHARD, TOKENS = 8, 64, 8192


@dataclass
class Rollout:
    head: str
    reply: list[int]
    push: str | None
    shown: dict  # what the explorer lists and filters by
    detail: dict = field(default_factory=dict)  # what it shows once the rollout is opened


def merged(found: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    values, units = torch.cat([v for v, _ in found], -1), torch.cat([u for _, u in found], -1)
    best = values.topk(TOP, dim=-1)
    return best.values, units.gather(-1, best.indices)


@torch.no_grad()
def read(model: M.Model, circuits: Mapping[str, tuple[Circuit, np.ndarray]], rollouts: Sequence[Rollout],
         pushes: Mapping[str, torch.Tensor], reference: tuple[torch.Tensor, torch.Tensor],
         batch_size: int) -> list[dict]:  # fmt: skip
    """Each rollout read under its push; level holds each circuit's level at each token, in float32."""
    mean, spread = (t.to(model.device) for t in reference)

    def one(part: list[int], push: torch.Tensor | None) -> list[dict]:
        b = M.batch(model, [rollouts[i].head for i in part], [rollouts[i].reply for i in part])
        weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
        found: dict[str, list] = {"up": [], "down": [], "over_up": [], "over_down": []}

        def seen(site: M.Site, x: torch.Tensor) -> None:
            z = (x.float() - mean[site.span]) / spread[site.span]
            over = torch.einsum("btw,bt->bw", z, weight)
            for side, sign in (("up", 1.0), ("down", -1.0)):
                for key, values in ((side, sign * z), (f"over_{side}", sign * over)):
                    best = values.topk(TOP, dim=-1)
                    found[key].append((best.values, best.indices + site.start))

        with ExitStack() as stack:
            stack.enter_context(nullcontext() if push is None else M.steer(model, push))
            levels = [stack.enter_context(monitor(model, c, units)) for c, units in circuits.values()]
            stack.enter_context(M.tap(model.sites, seen))
            M.forward(model, b)
            level = torch.stack([f() for f in levels], -1)
        (up, up_units), (down, down_units), (over_up, over_up_units), (over_down, over_down_units) = (
            merged(found[key]) for key in ("up", "down", "over_up", "over_down")
        )
        out = []
        for row, i in enumerate(part):
            keep = b.mask[row].bool()
            out.append({
                "ids": b.ids[row][keep].tolist(),
                "reply_start": int(keep.sum()) - len(rollouts[i].reply),
                "level": level[row][keep].cpu().numpy(),
                "up": (up_units[row][keep].int().cpu().numpy(), up[row][keep].clamp(-6e4, 6e4).cpu().numpy()),
                "down": (down_units[row][keep].int().cpu().numpy(),
                         (-down[row][keep]).clamp(-6e4, 6e4).cpu().numpy()),
                "over_up": [[int(u), round(float(v), 2)]
                            for v, u in zip(over_up[row], over_up_units[row], strict=True)],
                "over_down": [[int(u), round(-float(v), 2)]
                              for v, u in zip(over_down[row], over_down_units[row], strict=True)],
            })  # fmt: skip
        return out

    got: list[dict] = [{} for _ in rollouts]
    for key in dict.fromkeys(r.push for r in rollouts):
        mine = [i for i, r in enumerate(rollouts) if r.push == key]
        sizes = [len(M.tokens(model, rollouts[i].head)) + len(rollouts[i].reply) for i in mine]
        for p in M.packed(sizes, batch_size, TOKENS):
            part = [mine[j] for j in p]
            for i, row in zip(part, one(part, None if key is None else pushes[key]), strict=True):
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


def write(model: M.Model, names: list[str], rollouts: Sequence[Rollout], got: list[dict], where: Path) -> list[int]:
    """Writes the rollouts read; returns every unit named."""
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
            level = {n: round(float(over[:, j].mean()), 3) if len(over) else None for j, n in enumerate(names)}
            index.append(rollouts[i].shown | {"id": i, "shard": shard, "start": start, "length": length,
                                              "reply_start": g["reply_start"], "level": level,
                                              "up": g["over_up"], "down": g["over_down"]})  # fmt: skip
            detail.append(rollouts[i].detail | {"tokens": pieces(model, g["ids"])})
            start += length
        (where / f"shard-{shard:03d}.json").write_text(json.dumps({"tokens": start, "rollouts": detail},
                                                                  ensure_ascii=False))  # fmt: skip
    sites = [{"layer": s.layer, "kind": s.kind, "width": s.width, "start": s.start} for s in model.sites]
    head = {"circuits": names, "top": TOP, "shard": SHARD, "layers": model.n_layers, "sites": sites}
    (where / "index.json").write_text(json.dumps(head | {"rollouts": index}, ensure_ascii=False))
    return sorted(named)


def labels(circuit: Circuit, units: list[int], where: Path) -> int:
    """Neuron Lens's labels of both poles of the units, a file per layer; none for a model it has not labelled."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from neuron_lens import arch

    chosen = np.array(units, dtype=np.int64)
    by_layer: dict[int, dict] = {layer: {} for layer in range(int(circuit.layer.max()) + 1)}
    try:
        dataset, stem = arch.homes(circuit.model)[1], arch.stem(circuit.model)
        for layer, kind in sorted({(int(circuit.layer[u]), str(circuit.kind[u])) for u in chosen}):
            folder = {"mlp": "neurons", "attn": "attn_neurons"}[kind]
            path = hf_hub_download(dataset, f"{stem}/{folder}/labels/L{layer:02d}.parquet", repo_type="dataset")
            poles = {(r["neuron"], r["pole"]): {c: none(r[c]) for c in ("fires", "fires_conf", "writes", "writes_conf")}
                     for r in pq.read_table(path).to_pylist()}  # fmt: skip
            for u in chosen[(circuit.layer[chosen] == layer) & (circuit.kind[chosen] == kind)].tolist():
                plus, minus = poles.get((int(circuit.neuron[u]), 1)), poles.get((int(circuit.neuron[u]), -1))
                if plus or minus:
                    by_layer[layer][u] = {"plus": plus, "minus": minus}
    except Exception as error:  # noqa: BLE001
        print(f"no labels ({type(error).__name__})", flush=True)
        return 0
    where.mkdir(parents=True, exist_ok=True)
    for layer, mine in by_layer.items():
        (where / f"L{layer:02d}.json").write_text(json.dumps(mine, ensure_ascii=False, allow_nan=False))
    return sum(map(len, by_layer.values()))


def none(value):
    return None if isinstance(value, float) and value != value else value


@torch.no_grad()
def levels(model: M.Model, circuits: Mapping[str, tuple[Circuit, np.ndarray]], heads: Sequence[str],
           replies: Sequence[list[int]], batch_size: int) -> dict[str, tuple[list[float], list[float]]]:  # fmt: skip
    """Each circuit's level, read on its units, at the last prompt token and over the reply, reply by reply."""
    out = {c: ([0.0] * len(heads), [0.0] * len(heads)) for c in circuits}
    sizes = [len(M.tokens(model, h)) + len(r) for h, r in zip(heads, replies, strict=True)]
    for part in M.packed(sizes, batch_size, TOKENS):
        b = M.batch(model, [heads[i] for i in part], [replies[i] for i in part])
        with ExitStack() as stack:
            read = {c: stack.enter_context(monitor(model, circuit, units)) for c, (circuit, units) in circuits.items()}
            M.forward(model, b)
            for c, level in read.items():
                got = level().float()
                before = got[torch.arange(len(part)), b.last]
                during = (got * b.reply).sum(1) / b.reply.sum(1).clamp_min(1)
                for row, i in enumerate(part):
                    out[c][0][i], out[c][1][i] = float(before[row]), float(during[row])
    return out
