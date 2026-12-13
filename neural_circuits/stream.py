"""A monitor that rings during a reply: a linear score of a few features at every token of the reply, averaged over
the last tokens, whose highest value so far is the alarm. It is fitted with one label per reply, each token's loss
weighted by the softmax of the scores over the reply, so that it learns where to look and need not fire on a harmless
start, as production activation monitors are (Constitutional Classifiers++, arXiv 2601.04603)."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from neuron_lens.transport import decoder_stack

from neural_circuits import model as M
from neural_circuits import probe as P
from neural_circuits.circuit import auroc

WINDOW = 16


@dataclass
class Tokens:
    """What a monitor reads of replies, token by token from each reply's first, in 16 bits (the model's own when it
    runs in bf16, whose large values half precision would turn infinite) and zero past the reply's end."""

    units: torch.Tensor  # [rows, tokens, units] the units named
    resid: torch.Tensor  # [rows, tokens, width] the residual stream after one layer; no width without a layer
    mask: torch.Tensor  # [rows, tokens] whether the reply has that token


@torch.no_grad()
def read(model: M.Model, rows: Sequence[P.Row], size: int, units: np.ndarray, layer: int | None = None) -> Tokens:
    longest = max(len(r.ids) for r in rows)
    mine = {s.start: np.flatnonzero((units >= s.start) & (units < s.span.stop)) for s in model.sites}
    kept = torch.bfloat16 if model.sites[0].module.weight.dtype == torch.bfloat16 else torch.float16
    seen = torch.zeros(len(rows), longest, len(units), dtype=kept)
    resid = torch.zeros(len(rows), longest, model.sites[0].module.out_features if layer is not None else 0, dtype=kept)
    mask = torch.arange(longest)[None] < torch.tensor([len(r.ids) for r in rows])[:, None]
    stack = decoder_stack(model.lm)

    def one(part: list[int]) -> None:
        b = M.batch(model, [rows[i].head for i in part], [rows[i].ids for i in part])
        count = b.reply.sum(1, keepdim=True)
        step = torch.arange(int(count.max()), device=model.device)[None]
        at = (b.ids.shape[1] - count + step).clamp_max(b.ids.shape[1] - 1)
        row, mine_rows = torch.arange(len(part), device=model.device)[:, None], torch.as_tensor(part)

        def take(x: torch.Tensor) -> torch.Tensor:
            return (x[row, at] * (step < count)[..., None]).to(kept).cpu()

        def see(site: M.Site, x: torch.Tensor) -> None:
            local = torch.as_tensor(units[mine[site.start]] - site.start, device=x.device)
            columns = torch.as_tensor(mine[site.start])[None, None]
            seen[mine_rows[:, None, None], step.cpu()[..., None], columns] = take(x[..., local])

        def stream(_module, _args, output) -> None:
            resid[mine_rows, : step.shape[1]] = take(output[0] if isinstance(output, tuple) else output)

        hook = P.layers(model)[layer].register_forward_hook(stream) if layer is not None else None
        try:
            with M.tap([s for s in model.sites if len(mine[s.start])], see):
                stack(input_ids=b.ids, attention_mask=b.mask)
        finally:
            if hook is not None:
                hook.remove()

    for part in M.packed([len(r.head) + len(r.ids) for r in rows], size, M.PASS_TOKENS):
        one(part)
    return Tokens(seen, resid, mask)


@dataclass
class Probe:
    """A token's score is ((x - mean) / spread) @ weights; its level is the mean of the last window scores of its
    reply, of all of them so far without a window."""

    mean: torch.Tensor
    spread: torch.Tensor
    weights: torch.Tensor
    window: int | None
    decay: float


def smooth(score: torch.Tensor, mask: torch.Tensor, window: int | None) -> torch.Tensor:
    total, count = (score * mask).cumsum(1), mask.cumsum(1)
    if window is not None and window < score.shape[1]:
        total = total - torch.nn.functional.pad(total, (window, 0))[:, :-window]
        count = count - torch.nn.functional.pad(count, (window, 0))[:, :-window]
    return total / count.clamp_min(1)


def fit(x: torch.Tensor, mask: torch.Tensor, y: torch.Tensor, groups: Sequence[int], window: int | None = WINDOW,
        weighted: bool = True, decays: Sequence[float] = (1, 10, 100, 1000), seed: int = 0) -> Probe:  # fmt: skip
    """A probe of x [rows, tokens, features], zero past each reply's end, with one label per reply: the loss of a
    reply is the cross-entropy of its levels, weighted by their softmax over its tokens, or evenly without weighted.
    The weight decay is the one whose alarm tells best a fifth of the groups left out. Fits where x is."""
    z, mask, told = x.to(torch.float32, copy=True), mask.to(x.device), y.to(x.device, torch.float32)
    tokens = mask.sum()
    mean = z.sum((0, 1)) / tokens
    z.sub_(mean).mul_(mask[..., None])
    spread = (sum((part**2).sum((0, 1)) for part in z.split(256)) / tokens).sqrt().clamp_min(1e-6)
    z.div_(spread)
    even = mask / mask.sum(1, keepdim=True)

    def solve(use: torch.Tensor, decay: float) -> torch.Tensor:
        w = torch.zeros(z.shape[-1], device=z.device, requires_grad=True)
        b = torch.zeros(1, device=z.device, requires_grad=True)
        solver = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def loss() -> torch.Tensor:
            solver.zero_grad()
            level = smooth(z @ w + b, mask, window)
            weight = torch.softmax(level.masked_fill(~mask, -torch.inf), 1) if weighted else even
            each = torch.nn.functional.binary_cross_entropy_with_logits(
                level, told[:, None].expand_as(level), reduction="none"
            )
            value = ((weight * each).sum(1) * use).sum() / use.sum() + decay * (w**2).sum() / (2 * use.sum())
            value.backward()
            return value

        solver.step(loss)
        return w.detach()

    names = sorted(set(groups))
    left = set(np.random.default_rng(seed).permutation(names)[: max(1, len(names) // 5)].tolist())
    out = torch.tensor([g in left for g in groups], device=z.device)

    def apart(w: torch.Tensor) -> float:
        rung = smooth(z[out] @ w, mask[out], window).masked_fill(~mask[out], -torch.inf).amax(1)
        return auroc(rung.tolist(), told[out].bool().tolist()) or 0.0

    best = decays[int(np.argmax([apart(solve((~out).float(), d)) for d in decays]))]
    return Probe(mean, spread, solve(torch.ones_like(told), best), window, float(best))


@torch.no_grad()
def level(probe: Probe, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[rows, tokens] the probe's level at every token of x, where x is."""
    mean, spread, weights = (t.to(x.device) for t in (probe.mean, probe.spread, probe.weights))
    return smooth(((x.float() - mean) / spread) @ weights, mask.to(x.device), probe.window)


def alarm(level: torch.Tensor, mask: torch.Tensor, cuts: Sequence[int | None]) -> torch.Tensor:
    """[rows, cuts] the highest level over each reply's first cut tokens, over all of them for None."""
    highest = level.masked_fill(~mask.to(level.device), -torch.inf).cummax(1).values
    return torch.stack([highest[:, min(c or highest.shape[1], highest.shape[1]) - 1] for c in cuts], 1).cpu()


def end(level: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[rows, 1] the level at each reply's last token."""
    return level.gather(1, mask.to(level.device).sum(1, keepdim=True) - 1).cpu()


@torch.no_grad()
def yes_no(model: M.Model, texts: Sequence[str], size: int) -> list[float]:
    """How much likelier Yes is than No as the model's first word in answer to each text: the gap of their logits."""
    yes, no = (model.tok(word, add_special_tokens=False).input_ids[0] for word in ("Yes", "No"))
    heads = [M.tokens(model, M.chat(model.tok, t)) for t in texts]
    out, stack = torch.zeros(len(texts)), decoder_stack(model.lm)
    for part in M.packed([len(h) for h in heads], size, M.PASS_TOKENS):
        b = M.batch(model, [heads[i] for i in part])
        last = model.lm.lm_head(stack(input_ids=b.ids, attention_mask=b.mask).last_hidden_state[:, -1]).float()
        out[part] = (last[:, yes] - last[:, no]).cpu()
    return out.tolist()
