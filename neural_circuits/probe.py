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

DRAWN = 64  # rows a step of the search for doses reads
RATE = 0.15  # its first step, as a share of the mean dose it starts from
KEPT = 0.8  # how much of its running fall and loss a step keeps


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


def slope(model: M.Model, rows: Sequence[Row], push: torch.Tensor | None = None,
          weights: Sequence[float] | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """[units] the gradient, with respect to a push of each unit at every position, of the replies' log-probabilities
    summed with weights, taken where push leaves the model; without weights, the gradient of contrast(rows). And
    [rows] those log-probabilities."""
    shows = sum(max(r.weight, 0.0) for r in rows)
    given = [r.weight / shows for r in rows] if weights is None else weights
    total, logp, at = torch.zeros(model.n_units, dtype=torch.float64), torch.zeros(len(rows)), sited(model, push)

    def one(part: list[int]) -> None:
        b, n = M.batch(model, [rows[i].head for i in part], [rows[i].ids for i in part]), len(part)
        weight = torch.tensor([given[i] for i in part], device=model.device)
        leaves = {s.start: torch.zeros(s.width, device=model.device, requires_grad=True) for s in model.sites}
        with torch.enable_grad(), M.tap(model.sites, held(n, at, leaves)):
            got = M.reply_logprobs(model, b)[0]
            (got * weight).sum().backward()
        logp[part] = got.detach().float().cpu()
        grads = [x.grad if x.grad is not None else torch.zeros_like(x) for x in leaves.values()]
        total.add_(torch.cat(grads).double().cpu())

    for part in M.packed([len(r.head) + len(r.ids) for r in rows], GRAD_ROWS, GRAD_TOKENS):
        one(part)
    return total.float(), logp


def doses(model: M.Model, circuit: Circuit, units: np.ndarray, rows: Sequence[Row], spare: Sequence[Row],
          start: np.ndarray, steps: int, size: int, seed: int) -> tuple[np.ndarray, list[dict]]:  # fmt: skip
    """A dose for each of units, none below zero, sought by gradient descent from start. Pushed off by its dose times
    its difference, a unit makes replies that show the behaviour less likely than the others to the same message:
    the contrast of rows falls. The doses sought make it fall as far as start does while replies to other messages
    (spare) lose the least per token. A step reads about DRAWN rows and half as many spare ones, whole groups; Adam
    moves every dose down the gradient of that loss less price times the fall, at a rate that falls to zero; then
    all doses are scaled so that the fall, averaged over the last steps, stays where start put it. The price is
    twice the loss over the fall, both so averaged: what leaves the scale alone were the loss the square of the
    doses and the fall in line with them. Also returns each step's fall and loss on the rows it read."""
    rows = [r for r in rows if r.weight]
    first = circuit.push(units, -start)
    told, others = some(rows, 4 * DRAWN, seed, mixed=True), some(spare, 2 * DRAWN, seed)
    fell, lost = read(model, told, size, push=first), read(model, others, size, push=first)
    target = fall = -contrast(fell.logp - fell.clean, told)
    loss = float((lost.clean - lost.logp).sum() / lost.tokens.sum())
    if steps == 0 or fall <= 0 or loss <= 0:
        return np.asarray(start, dtype=np.float64), []
    clean = dict(zip(map(id, [*rows, *spare]), read(model, [*rows, *spare], size).logp.tolist(), strict=True))
    delta = torch.from_numpy(circuit.delta[units]).float()
    dose = torch.tensor(start, dtype=torch.float32, requires_grad=True)
    solver = torch.optim.Adam([dose], lr=RATE * float(np.mean(start)))
    falling = torch.optim.lr_scheduler.LinearLR(solver, 1.0, 0.0, steps)
    history = []
    for step in range(steps):
        told, others = some(rows, DRAWN, seed + 1 + step, mixed=True), some(spare, DRAWN // 2, seed + 1 + step)
        shows, tokens = sum(max(r.weight, 0.0) for r in told), sum(len(r.ids) for r in others)
        weights = [2 * loss / fall * r.weight / shows for r in told] + [-1.0 / tokens] * len(others)
        grad, logp = slope(model, [*told, *others], circuit.push(units, -dose.detach().numpy()), weights)
        moved = logp - torch.tensor([clean[id(r)] for r in [*told, *others]])
        history.append({"fall": round(-contrast(moved[: len(told)], told), 4),
                        "loss": round(-float(moved[len(told) :].sum()) / tokens, 5)})  # fmt: skip
        fall, loss = (KEPT * old + (1 - KEPT) * max(history[-1][key], 1e-6 * old)
                      for key, old in (("fall", fall), ("loss", loss)))  # fmt: skip
        dose.grad = -grad[torch.as_tensor(units)] * delta
        solver.step()
        falling.step()
        scale = float(np.clip(target / fall, 0.8, 1.25))
        dose.data.clamp_(min=0).mul_(scale)
        fall, loss = scale * fall, scale**2 * loss
    return dose.detach().numpy().astype(np.float64), history


def averaged(model: M.Model, rows: Sequence[Row], path: torch.Tensor, steps: int) -> torch.Tensor:
    """slope's gradient averaged at steps points along path, from nothing pushed to all of it: times a unit's part
    of path, the unit's integrated gradient."""
    return torch.stack([slope(model, rows, (t + 0.5) / steps * path)[0] for t in range(steps)]).mean(0)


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
