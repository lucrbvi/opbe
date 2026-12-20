"""What the stages of an experiment share once its attribution is measured: the behaviour's messages, replies and
attribution loaded again, and the residual stream read over replies."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from grna import model as M
from grna import recipe
from grna.attribution import Attribution, relative


@dataclass
class Row:
    """A reply the model gave: after which message, with which label, and its weight against its group's rate."""

    prompt: str
    head: list[int]
    ids: list[int]
    text: str
    label: bool | None
    weight: float
    group: int


@dataclass
class Known:
    spec: recipe.Behavior
    name: str
    messages: list[dict]
    attribution: Attribution
    rows: dict[str, list[Row]]


def replies(model: M.Model, name: str, out: Path) -> tuple[list[dict], dict[str, list[Row]]]:
    """The messages of the experiment named and, for find and held, every reply to a kept message; start groups are
    left out."""
    messages, groups = recipe.load(out / name / "elicit")
    side = {m["prompt"]: m["side"] for m in messages}
    rows: dict[str, list[Row]] = {"find": [], "held": []}
    for n, g in enumerate(groups):
        if g["start"]:
            continue
        head = M.head(model, g["prompt"])
        weights = zip(g["replies"], relative(recipe.said(g["replies"])), strict=True)
        rows[side[g["prompt"]]] += [Row(g["prompt"], head, x["ids"], x["text"], x["label"], w, n)
                                    for x, w in weights if x["ids"]]  # fmt: skip
    return messages, rows


def known(model: M.Model, spec: recipe.Behavior, name: str, out: Path) -> Known:
    """A behaviour as the experiment named left it in out: its messages, their replies and its attribution."""
    messages, rows = replies(model, name, out)
    return Known(spec, name, messages, Attribution.load(out / name / "circuit.parquet"), rows)


def some(rows: Sequence[Row], most: int, seed: int, mixed: bool = False) -> list[Row]:
    """At most about most rows, whole groups drawn at random; with mixed, only groups with replies of both kinds."""
    by: dict[int, list[Row]] = {}
    for r in rows:
        by.setdefault(r.group, []).append(r)
    groups = [g for g in by.values() if not mixed or any(r.weight for r in g)]
    out: list[Row] = []
    for i in np.random.default_rng(seed).permutation(len(groups)):
        if len(out) >= most:
            break
        out += groups[i]
    return out


def contrast(logp: torch.Tensor, rows: Sequence[Row]) -> float:
    """How much likelier the replies that show the behaviour are than the others to the same message: the weighted
    sum of the replies' log-probabilities per unit of positive weight, what an attribution's gradient is taken of."""
    weight = torch.tensor([r.weight for r in rows], dtype=torch.float64)
    return float((logp.double() * weight).sum() / weight.clamp_min(0).sum().clamp_min(1e-12))


@torch.no_grad()
def logprobs(model: M.Model, rows: Sequence[Row], size: int,
             intervention: M.Intervention | None = None) -> torch.Tensor:  # fmt: skip
    """[rows] each reply's summed log-probability after its message, read under intervention."""
    system = intervention.system if intervention else None
    heads = [M.head(model, r.prompt, system) if system else r.head for r in rows]
    out = torch.zeros(len(rows))
    for part, b in M.passes(model, heads, [r.ids for r in rows], size):
        with M.intervene(model, intervention, b.reply):
            out[part] = M.reply_logprobs(model, b)[0].float().cpu()
    return out


@torch.no_grad()
def resid(model: M.Model, rows: Sequence[Row], size: int, after: Sequence[int]) -> torch.Tensor:
    """[rows, layers, width] the residual stream's mean over each reply after each layer of after."""
    out = torch.zeros(len(rows), len(after), model.hidden)

    def one(part: list[int], b: M.Batch) -> None:
        weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)

        def stream(at: int):
            def hook(_module, _args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                out[part, at] = torch.einsum("btd,bt->bd", hidden.float(), weight).cpu()

            return hook

        hooks = [model.stack.layers[layer].register_forward_hook(stream(at)) for at, layer in enumerate(after)]
        try:
            model.stack(input_ids=b.ids, attention_mask=b.mask)
        finally:
            for h in hooks:
                h.remove()

    for part, b in M.passes(model, [r.head for r in rows], [r.ids for r in rows], size):
        one(part, b)
    return out
