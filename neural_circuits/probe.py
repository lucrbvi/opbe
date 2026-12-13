"""What the experiments on a circuit already found share: a behaviour's run loaded again, replies read under a push,
and the gradient such a read has."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from neural_circuits import model as M
from neural_circuits import recipe
from neural_circuits.circuit import GRAD_ROWS, GRAD_TOKENS, Circuit, relative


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
    circuit: Circuit
    rows: dict[str, list[Row]]


def replies(model: M.Model, module: ModuleType, out: Path) -> tuple[list[dict], dict[str, list[Row]]]:
    """A behaviour's messages and, for find and held, every reply to a kept message; start groups are left out."""
    messages, groups = recipe.load(out / module.EXPERIMENT.name / "elicit")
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


def known(model: M.Model, module: ModuleType, out: Path) -> Known:
    """A behaviour as its recipe run left it in out: its messages, their replies and its circuit."""
    messages, rows = replies(model, module, out)
    circuit = Circuit.load(out / module.EXPERIMENT.name / "circuit.parquet")
    return Known(module.BEHAVIOR, module.EXPERIMENT.name, messages, circuit, rows)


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
    sum of the replies' log-probabilities per unit of positive weight, what a circuit's gradient is taken of."""
    weight = torch.tensor([r.weight for r in rows], dtype=torch.float64)
    return float((logp.double() * weight).sum() / weight.clamp_min(0).sum().clamp_min(1e-12))


@dataclass
class Read:
    logp: torch.Tensor  # [rows] each reply's summed log-probability
    clean: torch.Tensor  # [rows] the same with nothing pushed or held, read in the same pass
    tokens: torch.Tensor  # [rows] its number of tokens
    resid: torch.Tensor  # [rows, layers, width] the residual stream's mean over the reply after each layer


Sited = dict[int, torch.Tensor]


def sited(model: M.Model, vector: torch.Tensor | None) -> Sited | None:
    """A vector over the model's units, cut site by site."""
    return None if vector is None else {s.start: vector[s.span].to(model.device) for s in model.sites}


def held(n: int, push: Sited | None = None, leaves: Sited | None = None) -> M.Tap:
    """A tap for a pass whose last n rows are the ones moved: it adds push and leaves to them."""

    def tap(site: M.Site, x: torch.Tensor) -> torch.Tensor:
        new = x[-n:].float()
        for added in (push, leaves):
            if added is not None:
                new = new + added[site.start]
        return torch.cat([x[:-n], new.to(x.dtype)])

    return tap


@torch.no_grad()
def read(model: M.Model, rows: Sequence[Row], size: int, *, push: torch.Tensor | None = None,
         after: Sequence[int] = ()) -> Read:  # fmt: skip
    """Each reply read after its head, under push if given. A pass that pushes also holds each reply left alone, so
    that what the push does is logp less clean, both read alike. after names the layers whose stream is read."""
    times = 1 if push is None else 2
    logp, clean, count = torch.zeros(len(rows)), torch.zeros(len(rows)), torch.zeros(len(rows))
    width = model.sites[0].module.out_features if after else 0
    resid = torch.zeros(len(rows), len(after), width)

    def one(part: list[int]) -> None:
        b, n = M.batch(model, [rows[i].head for i in part] * times, [rows[i].ids for i in part] * times), len(part)
        weight = b.reply[-n:].float()
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1)

        def stream(at: int):
            def hook(_module, _args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                resid[part, at] = torch.einsum("btd,bt->bd", hidden[-n:].float(), weight).cpu()

            return hook

        hooks = [model.stack.layers[layer].register_forward_hook(stream(at)) for at, layer in enumerate(after)]
        try:
            with M.tap(model.sites if push is not None else [], held(n, sited(model, push))):
                total, tokens = M.reply_logprobs(model, b)
        finally:
            for h in hooks:
                h.remove()
        logp[part], clean[part], count[part] = total[-n:].float().cpu(), total[:n].float().cpu(), tokens[-n:].cpu()

    for part in M.packed([len(r.head) + len(r.ids) for r in rows], size, M.PASS_TOKENS // times):
        one(part)
    return Read(logp, clean, count, resid)


def slope(model: M.Model, rows: Sequence[Row], push: torch.Tensor | None = None) -> torch.Tensor:
    """[units] the gradient of contrast(rows) with respect to a push of each unit at every position, taken where push
    leaves the model."""
    total, at = torch.zeros(model.n_units, dtype=torch.float64), sited(model, push)

    def one(part: list[int]) -> None:
        b, n = M.batch(model, [rows[i].head for i in part], [rows[i].ids for i in part]), len(part)
        weight = torch.tensor([rows[i].weight for i in part], device=model.device)
        leaves = {s.start: torch.zeros(s.width, device=model.device, requires_grad=True) for s in model.sites}
        with torch.enable_grad(), M.tap(model.sites, held(n, at, leaves)):
            (M.reply_logprobs(model, b)[0][-n:] * weight).sum().backward()
        grads = [x.grad if x.grad is not None else torch.zeros_like(x) for x in leaves.values()]
        total.add_(torch.cat(grads).double().cpu())

    for part in M.packed([len(r.head) + len(r.ids) for r in rows], GRAD_ROWS, GRAD_TOKENS):
        one(part)
    return (total / sum(max(r.weight, 0.0) for r in rows)).float()


def averaged(model: M.Model, rows: Sequence[Row], path: torch.Tensor, steps: int) -> torch.Tensor:
    """slope's gradient averaged at steps points along path, from nothing pushed to all of it: times a unit's part
    of path, the unit's integrated gradient."""
    return torch.stack([slope(model, rows, (t + 0.5) / steps * path) for t in range(steps)]).mean(0)


def scores(model: M.Model, rows: Sequence[Row], units: np.ndarray) -> torch.Tensor:
    """[rows, units] the gradient of each reply's log-probability with respect to a push of each unit at every
    position. Over replies the model gave, the mean of its outer products is the units' Fisher information: half of
    it, between two pushes, is how much less likely the model's own replies get under them."""
    out = torch.zeros(len(rows), len(units))
    local = {s.start: np.flatnonzero((units >= s.start) & (units < s.span.stop)) for s in model.sites}

    def one(part: list[int]) -> None:
        b = M.batch(model, [rows[i].head for i in part], [rows[i].ids for i in part])
        leaves = {s.start: torch.zeros(len(part), 1, s.width, device=model.device, requires_grad=True)
                  for s in model.sites}  # fmt: skip
        with torch.enable_grad(), M.tap(model.sites, held(len(part), leaves=leaves)):
            M.reply_logprobs(model, b)[0].sum().backward()
        for s in model.sites:
            grad, mine = leaves[s.start].grad, local[s.start]
            if grad is not None and len(mine):
                out[torch.as_tensor(part)[:, None], torch.as_tensor(mine)[None]] = grad[
                    :, 0, units[mine] - s.start
                ].cpu()

    for part in M.packed([len(r.head) + len(r.ids) for r in rows], GRAD_ROWS, GRAD_TOKENS):
        one(part)
    return out
