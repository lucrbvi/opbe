"""What the experiments on a circuit already found share: a behaviour's run loaded again, replies read under a push
with the units outside a set held still, the gradient such a read has, and the paths that gradient takes between
units."""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from neuron_lens import anatomy, rules
from neuron_lens.transport import decoder_stack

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
        head = M.tokens(model, M.chat(model.tok, g["prompt"]))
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


def layers(model: M.Model) -> Sequence[torch.nn.Module]:
    return decoder_stack(model.lm).layers


@dataclass
class Read:
    logp: torch.Tensor  # [rows] each reply's summed log-probability
    clean: torch.Tensor  # [rows] the same with nothing pushed or held, read in the same pass
    tokens: torch.Tensor  # [rows] its number of tokens
    units: torch.Tensor  # [windows, rows, units] the units' mean over the reply's first tokens, or over all of it
    resid: torch.Tensor  # [windows, rows, layers, width] the same for the residual stream after each layer


Sited = dict[int, torch.Tensor]


def sited(model: M.Model, vector: torch.Tensor | None) -> Sited | None:
    """A vector over the model's units, cut site by site."""
    return None if vector is None else {s.start: vector[s.span].to(model.device) for s in model.sites}


def held(n: int, push: Sited | None = None, free: Sited | None = None, leaves: Sited | None = None,
         seen: Callable[[M.Site, torch.Tensor], None] | None = None) -> M.Tap:  # fmt: skip
    """A tap for a pass whose last n rows are the ones moved: it adds push and leaves to them and, with free, holds
    every unit outside it at its value in the pass's first n rows, the same replies left alone. seen is given what
    the units become."""

    def tap(site: M.Site, x: torch.Tensor) -> torch.Tensor:
        new = x[-n:].float()
        for added in (push, leaves):
            if added is not None:
                new = new + added[site.start]
        if free is not None:
            new = torch.where(free[site.start], new, x[:n].float())
        if seen is not None:
            seen(site, new)
        return torch.cat([x[:-n], new.to(x.dtype)])

    return tap


def twice(model: M.Model, rows: Sequence[Row], part: list[int], both: bool) -> M.Batch:
    """The replies of a pass, with both a second time before themselves: the copy that is left alone."""
    times = 2 if both else 1
    return M.batch(model, [rows[i].head for i in part] * times, [rows[i].ids for i in part] * times)


@torch.no_grad()
def read(model: M.Model, rows: Sequence[Row], size: int, *, push: torch.Tensor | None = None,
         free: torch.Tensor | None = None, units: np.ndarray | None = None, after: Sequence[int] = (),
         windows: Sequence[int | None] = (None,)) -> Read:  # fmt: skip
    """Each reply read after its head, under push if given. With free, a flag for every unit, the others are held at
    the values they take without the push, at every position: only what passes through free units is left. A pass
    that moves anything also holds each reply left alone, so that what the push does is logp less clean, both read
    alike. units and after name what is read."""
    chosen = np.asarray([] if units is None else units, dtype=np.int64)
    mine = {s.start: np.flatnonzero((chosen >= s.start) & (chosen < s.span.stop)) for s in model.sites}
    moved = push is not None or free is not None
    tapped = [s for s in model.sites if moved or len(mine[s.start])]
    logp, clean, count = torch.zeros(len(rows)), torch.zeros(len(rows)), torch.zeros(len(rows))
    seen = torch.zeros(len(windows), len(rows), len(chosen))
    width = model.sites[0].module.out_features if after else 0
    resid = torch.zeros(len(windows), len(rows), len(after), width)

    def one(part: list[int]) -> None:
        b, n = twice(model, rows, part, moved), len(part)
        order = b.reply[-n:].long().cumsum(1)
        weight = torch.stack([b.reply[-n:] & (order <= (w or order.shape[1])) for w in windows]).float()
        weight = weight / weight.sum(2, keepdim=True).clamp_min(1)

        def see(site: M.Site, x: torch.Tensor) -> None:
            if len(mine[site.start]):
                local = torch.as_tensor(chosen[mine[site.start]] - site.start, device=x.device)
                means = torch.einsum("btu,wbt->wbu", x[..., local], weight)
                seen[:, torch.as_tensor(part)[:, None], torch.as_tensor(mine[site.start])[None]] = means.cpu()

        def stream(at: int):
            def hook(_module, _args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                resid[:, part, at] = torch.einsum("btd,wbt->wbd", hidden[-n:].float(), weight).cpu()

            return hook

        hooks = [layers(model)[layer].register_forward_hook(stream(at)) for at, layer in enumerate(after)]
        try:
            with M.tap(tapped, held(n, sited(model, push), sited(model, free), seen=see)):
                total, tokens = M.reply_logprobs(model, b)
        finally:
            for h in hooks:
                h.remove()
        logp[part], clean[part], count[part] = total[-n:].float().cpu(), total[:n].float().cpu(), tokens[-n:].cpu()

    budget = M.PASS_TOKENS // (8 if free is not None else 2 if moved else 1)
    for part in M.packed([len(r.head) + len(r.ids) for r in rows], size, budget):
        one(part)
    return Read(logp, clean, count, seen, resid)


def graded(model: M.Model, rows: Sequence[Row], free: object, relp: bool) -> list[list[int]]:
    """The passes of a gradient over rows: half as many tokens a pass when it holds the replies twice or runs RelP."""
    budget = GRAD_TOKENS // (1 if free is None and not relp else 2)
    return M.packed([len(r.head) + len(r.ids) for r in rows], GRAD_ROWS, budget)


def slope(model: M.Model, rows: Sequence[Row], *, push: torch.Tensor | None = None,
          free: torch.Tensor | None = None, relp: bool = False) -> torch.Tensor:  # fmt: skip
    """[units] the gradient of contrast(rows) with respect to a push of each unit at every position, taken where push
    leaves the model. With free, the other units are held as read holds them, so that the gradient counts only the
    paths through free units and is zero outside them. With relp, by Neuron Lens's RelP rules instead of the model's
    own derivatives."""
    total, at, kept = torch.zeros(model.n_units, dtype=torch.float64), sited(model, push), sited(model, free)

    def one(part: list[int]) -> None:
        b, n = twice(model, rows, part, free is not None), len(part)
        weight = torch.tensor([rows[i].weight for i in part], device=model.device)
        leaves = {s.start: torch.zeros(s.width, device=model.device, requires_grad=True) for s in model.sites}
        with (
            torch.enable_grad(),
            M.relp(model) if relp else nullcontext(),
            M.tap(model.sites, held(n, at, kept, leaves)),
        ):
            (M.reply_logprobs(model, b)[0][-n:] * weight).sum().backward()
        grads = [x.grad if x.grad is not None else torch.zeros_like(x) for x in leaves.values()]
        total.add_(torch.cat(grads).double().cpu())

    for part in graded(model, rows, free, relp):
        one(part)
    return (total / sum(max(r.weight, 0.0) for r in rows)).float()


def averaged(model: M.Model, rows: Sequence[Row], path: torch.Tensor, steps: int,
             free: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    """slope's gradient averaged at steps points along path, from nothing pushed to all of it: times a unit's part
    of path, the unit's integrated gradient."""
    return torch.stack([slope(model, rows, push=(t + 0.5) / steps * path, free=free) for t in range(steps)]).mean(0)


def paths(model: M.Model, rows: Sequence[Row], nodes: np.ndarray, *, push: torch.Tensor | None = None,
          relp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """How slope's gradient, with only nodes free, splits by the first step it takes. link[i, j] is the part of node
    i's gradient that reaches node j straight through the residual stream and goes on from there; out[i] the part
    that reaches the output straight. A node's gradient is out plus its row of link."""
    stack, sites = decoder_stack(model.lm), model.sites
    free = torch.zeros(model.n_units, dtype=torch.bool)
    free[torch.as_tensor(nodes)] = True
    at, kept = sited(model, push), sited(model, free)
    at_site = np.searchsorted([s.start for s in sites], nodes, side="right") - 1
    norms = {s.start: anatomy.module(stack.layers[s.layer], getattr(anatomy.parts(stack.layers[s.layer]),
                                                                    "n1" if s.kind == "attn" else "n2"))
             for s in sites}  # fmt: skip
    reads = torch.zeros(len(nodes), sites[0].module.out_features, dtype=torch.float64, device=model.device)
    last = torch.zeros_like(reads[0])

    def one(part: list[int]) -> None:
        b, n = twice(model, rows, part, free is not None), len(part)
        weight = torch.tensor([rows[i].weight for i in part], device=model.device)
        leaves = {s.start: torch.zeros(s.width, device=model.device, requires_grad=True) for s in sites}
        units: Sited = {}
        ins: dict[int, torch.Tensor] = {}
        hooks = [norm.register_forward_pre_hook(lambda _m, args, key=key: ins.__setitem__(key, args[0]))
                 for key, norm in [*norms.items(), (-1, rules.final_norm(stack))]]  # fmt: skip
        try:
            with torch.enable_grad(), M.relp(model) if relp else nullcontext():
                with M.tap(sites, held(n, at, kept, leaves, seen=lambda s, x: units.__setitem__(s.start, x))):
                    loss = (M.reply_logprobs(model, b)[0][-n:] * weight).sum()
                reached = sorted({int(k) for k in at_site})
                grads = torch.autograd.grad(loss, [ins[-1], *(units[sites[k].start] for k in reached)],
                                            retain_graph=True)  # fmt: skip
                last.add_(grads[0].double().sum((0, 1)))
                for k, grad in zip(reached, grads[1:], strict=True):
                    start = sites[k].start
                    if not ins[start].requires_grad:
                        continue
                    for column in np.flatnonzero(at_site == k):
                        unit = int(nodes[column]) - start
                        onward = (grad[..., unit] * units[start][..., unit]).sum()
                        (step,) = torch.autograd.grad(onward, ins[start], retain_graph=True)
                        reads[column].add_(step.double().sum((0, 1)))
        finally:
            for h in hooks:
                h.remove()

    for part in graded(model, rows, free, relp):
        one(part)
    writes = torch.stack(
        [sites[k].module.weight[:, int(u) - sites[k].start] for k, u in zip(at_site, nodes, strict=True)]
    )
    order = torch.as_tensor(at_site, device=model.device)
    link = (writes.double() @ reads.T) * (order[:, None] < order[None, :])
    weight = sum(max(r.weight, 0.0) for r in rows)
    return (link / weight).float().cpu(), (writes.double() @ last / weight).float().cpu()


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

    for part in graded(model, rows, None, False):
        one(part)
    return out


def logistic(x: torch.Tensor, y: torch.Tensor, groups: Sequence[int], decays: Sequence[float] = (1, 10, 100, 1000),
             seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:  # fmt: skip
    """A logistic regression on standardised features: the mean, the deviation and the weights that score a row as
    ((x - mean) / deviation) @ weights. Its weight decay is the one that tells best a fifth of the groups left out."""
    mean, spread = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mean) / spread

    def fit(rows: torch.Tensor, decay: float) -> torch.Tensor:
        w, b = torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
        solver = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def loss() -> torch.Tensor:
            solver.zero_grad()
            fitted = torch.nn.functional.binary_cross_entropy_with_logits(z[rows] @ w + b, y[rows])
            value = fitted + decay * (w**2).sum() / (2 * len(rows))
            value.backward()
            return value

        solver.step(loss)
        return w.detach()

    names = sorted(set(groups))
    left = set(np.random.default_rng(seed).permutation(names)[: max(1, len(names) // 5)].tolist())
    out = torch.tensor([g in left for g in groups])
    told = [recipe.auroc((z[out] @ fit((~out).nonzero()[:, 0], d)).tolist(), y[out].bool().tolist()) or 0.0
            for d in decays]  # fmt: skip
    best = decays[int(np.argmax(told))]
    return mean, spread, fit(torch.arange(len(y)), best), float(best)
