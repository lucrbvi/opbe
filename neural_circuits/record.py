"""Rollouts recorded token by token, for the explorer: every prompt and reply of a run read again on the model, with
the push it was answered under, and what the circuits and the units did at each token.

At each token, each circuit's level (0 at its baseline's mean, 1 at its behaviour's, as Monitor reads it), and the
TOP units that rise and the TOP that fall the most among all units. A unit rises or falls against a reference: its
mean over the reply tokens of the rollouts given as the reference (the replies without the behaviour), in its
standard deviation there, floored at a tenth of its site's median so that a unit silent in the reference does not
divide by nothing. Over each reply, the same for the units' mean over the reply.

What it writes, in the directory given: index.json, a row per rollout with what the explorer lists and filters by,
and the units that moved most over its reply; shard-NNN.json, the tokens and details of SHARD rollouts; and
shard-NNN.bin, their numbers token by token, in blocks one after the other, each row-major over the shard's tokens:
the rising units (int32, TOP a token), the falling units (int32), the levels (float16, one per circuit), the rises
(float16, TOP a token) and the falls (float16). labels/Lxx.json give Neuron Lens's labels of the units named,
a file per layer (labels).
"""

import json
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.circuit import Circuit, Monitor

TOP = 8  # units that rise and that fall a token keeps
SHARD = 64  # rollouts a shard holds
TOKENS = 8192  # padded tokens a pass reads: each site's units are read as floats at every token
FLOOR = 0.1  # a unit's deviation is floored at this share of its site's median


@dataclass(frozen=True)
class Rollout:
    """A prompt's text up to the reply (the chat template applied), the reply's tokens, the push it was answered
    under (a key of the pushes given, or None), what the explorer lists of it (shown) and what it shows when it is
    opened (detail)."""

    head: str
    reply: list[int]
    push: str | None
    shown: dict
    detail: dict = field(default_factory=dict)


def passes(model: M.Model, rollouts: Sequence[Rollout], indices: Sequence[int], rows: int) -> list[list[int]]:
    sizes = [
        len(model.tok(rollouts[i].head, add_special_tokens=False).input_ids) + len(rollouts[i].reply) for i in indices
    ]
    return [[indices[j] for j in part] for part in M.packed(sizes, rows, TOKENS)]


def added(keep: torch.Tensor, total: torch.Tensor, square: torch.Tensor, site: M.Site, x: torch.Tensor) -> None:
    seen = x[keep].double()
    total[site.span] += seen.sum(0)
    square[site.span] += (seen**2).sum(0)


@torch.no_grad()
def reference(model: M.Model, rollouts: Sequence[Rollout], batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[units] each unit's mean over the replies' tokens, and its deviation there, floored per site."""
    total = torch.zeros(model.n_units, dtype=torch.float64, device=model.device)
    square = torch.zeros_like(total)
    count = 0
    for part in passes(model, rollouts, range(len(rollouts)), batch_size):
        b = M.batch(model, [rollouts[i].head for i in part], [rollouts[i].reply for i in part])
        with M.tap(model.sites, partial(added, b.reply.bool(), total, square)):
            M.forward(model, b, keep=1)
        count += int(b.reply.sum())
    mean = total / max(count, 1)
    spread = (square / max(count, 1) - mean**2).clamp_min(0).sqrt()
    for s in model.sites:
        spread[s.span] = spread[s.span].clamp_min(FLOOR * float(spread[s.span].median()))
    return mean.float(), spread.float()


def merged(found: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """The TOP largest of the candidates every site gave, as (values, units)."""
    values, units = torch.cat([v for v, _ in found], -1), torch.cat([u for _, u in found], -1)
    best = values.topk(TOP, dim=-1)
    return best.values, units.gather(-1, best.indices)


def read(model: M.Model, circuits: Mapping[str, tuple[Circuit, np.ndarray]], b: M.Batch, push: torch.Tensor | None,
         mean: torch.Tensor, spread: torch.Tensor) -> tuple:  # fmt: skip
    """One pass under the push: each circuit's level at every token [batch, position, circuits], the units that rise
    and fall most at every token, and over each reply, each as (values, units); a fall's value is its rise's
    opposite."""
    weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
    tokens: dict[str, list] = {"up": [], "down": []}
    whole: dict[str, list] = {"up": [], "down": []}

    def seen(site: M.Site, x: torch.Tensor) -> None:
        z = (x.float() - mean[site.span]) / spread[site.span]
        over = torch.einsum("btw,bt->bw", z, weight)
        for side, sign in (("up", 1.0), ("down", -1.0)):
            best = (sign * z).topk(TOP, dim=-1)
            tokens[side].append((best.values, best.indices + site.start))
            best = (sign * over).topk(TOP, dim=-1)
            whole[side].append((best.values, best.indices + site.start))

    with ExitStack() as stack:
        stack.enter_context(nullcontext() if push is None else M.steer(model, push))
        monitors = [stack.enter_context(Monitor(model, c, units)) for c, units in circuits.values()]
        stack.enter_context(M.tap(model.sites, seen))
        M.forward(model, b, keep=1)
        levels = torch.stack([m.level for m in monitors], -1)
    return levels, merged(tokens["up"]), merged(tokens["down"]), merged(whole["up"]), merged(whole["down"])


@torch.no_grad()
def record(
    model: M.Model,
    circuits: Mapping[str, tuple[Circuit, np.ndarray]],
    rollouts: Sequence[Rollout],
    pushes: Mapping[str, torch.Tensor],
    mean: torch.Tensor,
    spread: torch.Tensor,
    where: Path,
    batch_size: int,
) -> list[int]:
    """Writes the rollouts to where, each circuit read over its units given; returns every unit named."""
    where.mkdir(parents=True, exist_ok=True)
    names = list(circuits)
    got: list[dict] = [{} for _ in rollouts]
    for key in dict.fromkeys(r.push for r in rollouts):
        mine = [i for i, r in enumerate(rollouts) if r.push == key]
        push = None if key is None else pushes[key]
        for part in passes(model, rollouts, mine, batch_size):
            b = M.batch(model, [rollouts[i].head for i in part], [rollouts[i].reply for i in part])
            levels, up, down, over_up, over_down = read(model, circuits, b, push, mean, spread)
            for row, i in enumerate(part):
                keep = b.mask[row].bool()
                reply = b.reply[row][keep].bool()
                level = levels[row][keep]
                got[i] = {
                    "ids": b.ids[row][keep].tolist(),
                    "reply_start": int(keep.sum()) - len(rollouts[i].reply),
                    "level": level.half().cpu().numpy(),
                    "up": (
                        up[1][row][keep].int().cpu().numpy(),
                        up[0][row][keep].clamp(-6e4, 6e4).half().cpu().numpy(),
                    ),
                    "down": (
                        down[1][row][keep].int().cpu().numpy(),
                        (-down[0][row][keep]).clamp(-6e4, 6e4).half().cpu().numpy(),
                    ),
                    "over": {
                        name: level[reply].mean(0)[j].item() if bool(reply.any()) else None
                        for j, name in enumerate(names)
                    },
                    "over_up": [
                        [int(u), round(float(v), 2)] for v, u in zip(over_up[0][row], over_up[1][row], strict=True)
                    ],
                    "over_down": [
                        [int(u), round(-float(v), 2)] for v, u in zip(over_down[0][row], over_down[1][row], strict=True)
                    ],
                }
    return write(model, names, rollouts, got, where)


def pieces(model: M.Model, ids: Sequence[int], longest: int = 8) -> list[str]:
    """Each token's text: a character split over several tokens (an emoji, say) is shown whole at its last token,
    and its first tokens show nothing, instead of a replacement mark each."""
    out, start = [], 0
    for i in range(len(ids)):
        text = model.tok.decode(ids[start : i + 1])
        if text.endswith("\ufffd") and i - start < longest:
            out.append("")
        else:
            out.append(text)
            start = i + 1
    return out


def write(model: M.Model, names: list[str], rollouts: Sequence[Rollout], got: list[dict], where: Path) -> list[int]:
    index, named = [], set()
    for first in range(0, len(rollouts), SHARD):
        shard = first // SHARD
        part = range(first, min(first + SHARD, len(rollouts)))
        blocks = {
            "up_units": np.concatenate([got[i]["up"][0] for i in part]).astype("<i4"),
            "down_units": np.concatenate([got[i]["down"][0] for i in part]).astype("<i4"),
            "levels": np.concatenate([got[i]["level"] for i in part]).astype("<f2"),
            "up": np.concatenate([got[i]["up"][1] for i in part]).astype("<f2"),
            "down": np.concatenate([got[i]["down"][1] for i in part]).astype("<f2"),
        }
        (where / f"shard-{shard:03d}.bin").write_bytes(b"".join(block.tobytes() for block in blocks.values()))
        start, detail = 0, []
        for i in part:
            length = len(got[i]["ids"])
            named |= set(got[i]["up"][0].ravel().tolist()) | set(got[i]["down"][0].ravel().tolist())
            named |= {u for u, _ in got[i]["over_up"]} | {u for u, _ in got[i]["over_down"]}
            index.append(rollouts[i].shown | {
                "id": i, "shard": shard, "start": start, "length": length, "reply_start": got[i]["reply_start"],
                "level": {n: None if v is None else round(v, 3) for n, v in got[i]["over"].items()},
                "up": got[i]["over_up"], "down": got[i]["over_down"],
            })  # fmt: skip
            detail.append(rollouts[i].detail | {"tokens": pieces(model, got[i]["ids"])})
            start += length
        (where / f"shard-{shard:03d}.json").write_text(
            json.dumps({"tokens": start, "rollouts": detail}, ensure_ascii=False)
        )
    sites = [{"layer": s.layer, "kind": s.kind, "width": s.width, "start": s.start} for s in model.sites]
    head = {"circuits": names, "top": TOP, "shard": SHARD, "layers": model.n_layers, "sites": sites}
    (where / "index.json").write_text(json.dumps(head | {"rollouts": index}, ensure_ascii=False))
    return sorted(named)


def clean(label: dict | None) -> dict | None:
    """A label with a missing confidence (NaN in the catalog) written as none, which JSON can hold."""
    return None if label is None else {k: None if isinstance(v, float) and v != v else v for k, v in label.items()}


def labels(model: M.Model, circuit: Circuit, units: list[int], where: Path) -> int:
    """Neuron Lens's labels of the units, a file per layer; none for a model it has not labelled."""
    where.mkdir(parents=True, exist_ok=True)
    try:
        named = export.labels(circuit, np.array(units))
    except Exception as error:  # noqa: BLE001
        print(f"no labels ({type(error).__name__})", flush=True)
        return 0
    for layer in range(model.n_layers):
        mine = {u: {side: clean(got) for side, got in v.items()} for u, v in named.items()
                if int(circuit.layer[u]) == layer and (v["plus"] or v["minus"])}  # fmt: skip
        (where / f"L{layer:02d}.json").write_text(json.dumps(mine, ensure_ascii=False, allow_nan=False))
    return sum(1 for v in named.values() if v["plus"] or v["minus"])
