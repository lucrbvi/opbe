"""What the experiments on a circuit already found share: a behaviour's run loaded again, replies read under a push
with some units held still, and a vector added to the residual stream."""

from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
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


@dataclass
class Read:
    logp: torch.Tensor  # [rows] each reply's summed log-probability
    tokens: torch.Tensor  # [rows] its number of tokens
    units: torch.Tensor  # [windows, rows, units] the units' mean over the reply's first tokens, or over all of it
    resid: torch.Tensor  # [windows, rows, layers, width] the same for the residual stream after each layer


def layers(model: M.Model) -> Sequence[torch.nn.Module]:
    return decoder_stack(model.lm).layers


@contextmanager
def nudge(model: M.Model, layer: int, vector: torch.Tensor) -> Generator[None]:
    """Adds vector to the residual stream after a layer, at every position."""

    def hook(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        moved = hidden + vector.to(hidden.device, hidden.dtype)
        return (moved, *output[1:]) if isinstance(output, tuple) else moved

    handle = layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def read(model: M.Model, rows: Sequence[Row], size: int, *, push: torch.Tensor | None = None,
         still: np.ndarray | None = None, units: np.ndarray | None = None, after: Sequence[int] = (),
         windows: Sequence[int | None] = (None,), heads: Sequence[Sequence[int]] | None = None) -> Read:  # fmt: skip
    """Each reply read after its head, under push if given. still names units held at the values they take without
    the push, at every position: what the push does through them is cut. units and after name what is read; a unit
    held still is read as it would have been."""
    starts = [r.head for r in rows] if heads is None else list(heads)
    chosen = np.asarray([] if units is None else units, dtype=np.int64)
    held = np.asarray([] if still is None else still, dtype=np.int64)
    mine = {s.start: np.flatnonzero((chosen >= s.start) & (chosen < s.span.stop)) for s in model.sites}
    fixed = {s.start: torch.as_tensor(held[(held >= s.start) & (held < s.span.stop)] - s.start, device=model.device)
             for s in model.sites}  # fmt: skip
    reading = [s for s in model.sites if len(mine[s.start])]
    holding = [s for s in model.sites if len(fixed[s.start])]
    logp, count = torch.zeros(len(rows)), torch.zeros(len(rows))
    seen = torch.zeros(len(windows), len(rows), len(chosen))
    width = model.sites[0].module.out_features if after else 0
    resid = torch.zeros(len(windows), len(rows), len(after), width)

    def one(part: list[int]) -> None:
        b = M.batch(model, [starts[i] for i in part], [rows[i].ids for i in part])
        order = b.reply.long().cumsum(1)
        weight = torch.stack([b.reply & (order <= (w or order.shape[1])) for w in windows]).float()
        weight = weight / weight.sum(2, keepdim=True).clamp_min(1)
        kept: dict[int, torch.Tensor] = {}
        if holding:
            with M.tap(holding, lambda s, x: kept.__setitem__(s.start, x[..., fixed[s.start]].clone())):
                decoder_stack(model.lm)(input_ids=b.ids, attention_mask=b.mask)

        def hold(site: M.Site, x: torch.Tensor) -> torch.Tensor:
            x = x.clone()
            x[..., fixed[site.start]] = kept[site.start]
            return x

        def see(site: M.Site, x: torch.Tensor) -> None:
            local = torch.as_tensor(chosen[mine[site.start]] - site.start, device=x.device)
            means = torch.einsum("btu,wbt->wbu", x[..., local].float(), weight)
            seen[:, torch.as_tensor(part)[:, None], torch.as_tensor(mine[site.start])[None]] = means.cpu()

        def stream(n: int):
            def hook(_module, _args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                resid[:, part, n] = torch.einsum("btd,wbt->wbd", hidden.float(), weight).cpu()

            return hook

        with ExitStack() as stack:
            if push is not None:
                stack.enter_context(M.steer(model, push))
            if reading:
                stack.enter_context(M.tap(reading, see))
            if holding:
                stack.enter_context(M.tap(holding, hold))
            hooks = [layers(model)[layer].register_forward_hook(stream(n)) for n, layer in enumerate(after)]
            try:
                total, tokens = M.reply_logprobs(model, b)
            finally:
                for h in hooks:
                    h.remove()
        logp[part], count[part] = total.float().cpu(), tokens.cpu()

    for part in M.packed([len(h) + len(r.ids) for h, r in zip(starts, rows, strict=True)], size, M.PASS_TOKENS):
        one(part)
    return Read(logp, count, seen, resid)


def cost(model: M.Model, rows: Sequence[Row]) -> torch.Tensor:
    """[units] how much a push of each unit at every position disturbs replies the model gave: the mean over them of
    the squared gradient of the reply's log-probability, the diagonal of the Fisher information."""
    total = torch.zeros(model.n_units, dtype=torch.float64)

    def one(part: list[int]) -> None:
        b = M.batch(model, [rows[i].head for i in part], [rows[i].ids for i in part])
        pushes = {s.start: torch.zeros(len(part), 1, s.width, device=model.device, requires_grad=True)
                  for s in model.sites}  # fmt: skip
        with torch.enable_grad(), M.tap(model.sites, lambda s, x: (x.float() + pushes[s.start]).to(x.dtype)):
            M.reply_logprobs(model, b)[0].sum().backward()
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in pushes.values()]
        total.add_(torch.cat([g[:, 0].double().pow(2).sum(0) for g in grads]).cpu())

    for part in M.packed([len(r.head) + len(r.ids) for r in rows], GRAD_ROWS, GRAD_TOKENS):
        one(part)
    return (total / max(len(rows), 1)).float()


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
