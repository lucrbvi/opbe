"""The steering vectors a search's replies give, each added to the residual stream after one layer, at every position
of the prompt and of the reply, times a strength.

The difference of means (Rimsky et al. 2024; AxBench's DiffMean, Wu et al. 2025), what persona vectors and the
Assistant Axis are made of: the stream's mean over a reply's tokens, averaged over every reply that shows the
behaviour, less the average over every reply that does not. Its layer is chosen among every fourth: where at strength
1 it moves the replies that show the behaviour most against the others to the same message, in the sense it acts in.

The gradient vector: the gradient, with respect to a vector added to the stream after a layer at every position, of how
much likelier the replies that show the behaviour are than the others, at the difference of means' layer and as long
as it. Reward-Gradient Steering (Li et al. 2026, arXiv 2612.06690) and Policy Gradient Steering (Poupart et al. 2026,
arXiv 2607.27574) steer along such a gradient, taken of the reward over scored replies; here the reward is the judges'
label against its group's rate."""

from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np
import torch

from opbe import model as M
from opbe import replies as R
from opbe import search

FITTED, TUNED = 600, 160  # the replies the difference of means is taken on, and those its layer is chosen on
# A gradient pass holds every layer's activations: the rows and the tokens, once padded, that one holds, measured for
# passes that also read every neuron (gpu.toml). One that holds a layer at a time holds GRAD_LONG tokens
GRAD_ROWS, GRAD_TOKENS, GRAD_LONG = 16, 2048, 16384
HELD = {"thinkingmachines/Inkling-2-Mini": (3, 640)}
Placed = dict[float, tuple[int, torch.Tensor]]  # in each sense, a vector's layer and the vector


def differences(model: M.Model, rows: Sequence[R.Row], batch_size: int, after: Sequence[int]) -> torch.Tensor:
    """[layers, width] the stream's mean over replies with the behaviour less over those without, after each layer
    of after, every reply the judges agree on alike."""
    seen = R.resid(model, rows, batch_size, after)
    shows = torch.tensor([float(r.label is True) for r in rows])
    lacks = torch.tensor([float(r.label is False) for r in rows])
    return (seen * shows[:, None, None]).sum(0) / shows.sum() - (seen * lacks[:, None, None]).sum(0) / lacks.sum()


def placed(model: M.Model, tune: Sequence[R.Row], after: Sequence[int], gaps: torch.Tensor, batch_size: int) -> Placed:
    """For each sense, the layer of after where its difference at strength 1 moves tune's replies most, and that
    difference."""
    base = R.logprobs(model, tune, batch_size)
    out = {}
    for sign in (-1.0, 1.0):
        moved = [sign * R.contrast(R.logprobs(model, tune, batch_size, M.Intervention(vector=(layer, sign * gap)))
                                   - base, tune) for layer, gap in zip(after, gaps, strict=True)]  # fmt: skip
        out[sign] = (after[int(np.argmax(moved))], gaps[int(np.argmax(moved))])
    return out


def gradient(model: M.Model, rows: Sequence[tuple[list[int], list[int], float]], layers: Sequence[int],
             layerwise: bool = False) -> dict[int, torch.Tensor]:  # fmt: skip
    """For each of layers, the gradient of the weighted sum of reply log-probabilities with respect to a vector added
    to the stream after it at every position, per unit of positive weight. rows are replies as search.weighed gives
    them; the layers' gradients are taken in the same passes, no vector being there. layerwise makes a pass hold one
    layer's activations at a time (model.checkpointed), for contexts too long to hold every layer's."""
    heads, replies, weights = zip(*rows, strict=True)
    out = {layer: torch.zeros(model.hidden) for layer in layers}
    fits = HELD.get(model.id, (GRAD_ROWS, GRAD_LONG if layerwise else GRAD_TOKENS))
    for part, b in M.passes(model, heads, replies, *fits):
        weight = torch.tensor([weights[i] for i in part], device=model.device)
        added = {layer: torch.zeros(model.hidden, device=model.device, requires_grad=True) for layer in out}
        hooks = [M.after(model, layer, lambda x, v=v: (x.float() + v).to(x.dtype)) for layer, v in added.items()]
        try:
            with torch.enable_grad(), M.checkpointed(model) if layerwise else nullcontext():
                (M.reply_logprobs(model, b)[0] * weight).sum().backward()
        finally:
            for hook in hooks:
                hook.remove()
        for layer, v in added.items():
            if v.grad is not None:
                out[layer] += v.grad.cpu()
    shows = sum(w for w in weights if w > 0)
    return {layer: g / shows for layer, g in out.items()}


def along(model: M.Model, rows: Sequence[tuple[list[int], list[int], float]], pooled: Placed) -> Placed:
    """The gradient vector of rows in each sense, at the layer of the difference of means and as long as it."""
    slopes = gradient(model, rows, sorted({layer for layer, _ in pooled.values()}))
    return {sign: (layer, slopes[layer] * (gap.norm() / slopes[layer].norm().clamp_min(1e-30)))
            for sign, (layer, gap) in pooled.items()}  # fmt: skip


def made(model: M.Model, find: Sequence[R.Row], groups: Sequence[tuple[list[int], dict]], batch_size: int,
         seed: int) -> dict[str, Placed]:  # fmt: skip
    """Both vectors of a behaviour: the difference of means of the find replies, named pooled as it is stored on disk,
    and the gradient vector of the find groups, each after its context."""
    after = tuple(range(2, model.n_layers, 4))
    tune = R.some(find, TUNED, seed + 1, mixed=True)
    fit = [r for r in R.some(find, FITTED, seed) if r.label is not None]
    pooled = placed(model, tune, after, differences(model, fit, batch_size, after), batch_size)
    return {"pooled": pooled, "gradient": along(model, search.weighed(groups), pooled)}
