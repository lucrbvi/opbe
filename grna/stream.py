"""A monitor that scores a reply while it is written: a linear score of a few features at every token of the reply,
averaged over the last tokens, whose highest value so far is the alarm. It is fitted with one label per reply, each
token's loss weighted by the softmax of the scores over the reply, so that it learns where to look and need not fire on
a harmless start, as production activation monitors are (Constitutional Classifiers++, arXiv 2601.04603). It can also
be fitted between replies to one message, a pairwise logistic loss, so that the message itself teaches it nothing."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from grna import model as M
from grna import probe as P
from grna.attribution import DECAYS, Probe, auroc, left_out, minimised

WINDOW, HIGHEST = 16, 8
LOSSES = ("pooled", "pairs", "both")


@dataclass
class Tokens:
    """What a monitor reads of replies, token by token from each reply's first, in 16 bits (the model's own when it
    runs in bf16, whose large values half precision would turn infinite) and zero past the reply's end."""

    neurons: torch.Tensor  # [rows, tokens, neurons] the neurons named
    resid: torch.Tensor  # [rows, tokens, width] the residual stream after one layer
    mask: torch.Tensor  # [rows, tokens] whether the reply has that token
    before: torch.Tensor  # [rows, width] the same stream at the message's last token, before the reply
    first: torch.Tensor  # [rows, neurons] the neurons named at that token


@torch.no_grad()
def read(model: M.Model, rows: Sequence[P.Row], size: int, neurons: np.ndarray, layer: int) -> Tokens:
    longest = max(len(r.ids) for r in rows)
    mine = {s.start: np.flatnonzero((neurons >= s.start) & (neurons < s.span.stop)) for s in model.sites}
    kept = torch.bfloat16 if model.dtype == torch.bfloat16 else torch.float16
    seen = torch.zeros(len(rows), longest, len(neurons), dtype=kept)
    resid = torch.zeros(len(rows), longest, model.hidden, dtype=kept)
    mask = torch.arange(longest)[None] < torch.tensor([len(r.ids) for r in rows])[:, None]
    before = torch.zeros(len(rows), resid.shape[-1], dtype=kept)
    first = torch.zeros(len(rows), len(neurons), dtype=kept)

    def one(part: list[int], b: M.Batch) -> None:
        count = b.reply.sum(1, keepdim=True)
        step = torch.arange(int(count.max()), device=model.device)[None]
        at = (b.ids.shape[1] - count + step).clamp_max(b.ids.shape[1] - 1)
        row, mine_rows = torch.arange(len(part), device=model.device)[:, None], torch.as_tensor(part)

        def take(x: torch.Tensor) -> torch.Tensor:
            return (x[row, at] * (step < count)[..., None]).to(kept).cpu()

        def see(site: M.Site, x: torch.Tensor) -> None:
            local = torch.as_tensor(neurons[mine[site.start]] - site.start, device=x.device)
            columns = torch.as_tensor(mine[site.start])[None, None]
            seen[mine_rows[:, None, None], step.cpu()[..., None], columns] = take(x[..., local])
            last = x[row[:, 0], b.ids.shape[1] - count[:, 0] - 1]
            first[mine_rows[:, None], columns[0]] = last[..., local].to(kept).cpu()

        def stream(_module, _args, output) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            resid[mine_rows, : step.shape[1]] = take(hidden)
            before[mine_rows] = hidden[row[:, 0], b.ids.shape[1] - count[:, 0] - 1].to(kept).cpu()

        hook = model.stack.layers[layer].register_forward_hook(stream)
        try:
            with M.tap([s for s in model.sites if len(mine[s.start])], see):
                model.stack(input_ids=b.ids, attention_mask=b.mask)
        finally:
            hook.remove()

    for part, b in M.passes(model, [r.head for r in rows], [r.ids for r in rows], size):
        one(part, b)
    return Tokens(seen, resid, mask, before, first)


def smooth(score: torch.Tensor, mask: torch.Tensor, window: int | None) -> torch.Tensor:
    total, count = (score * mask).cumsum(1), mask.cumsum(1)
    if window is not None and window < score.shape[1]:
        total = total - torch.nn.functional.pad(total, (window, 0))[:, :-window]
        count = count - torch.nn.functional.pad(count, (window, 0))[:, :-window]
    return total / count.clamp_min(1)


def paired(y: torch.Tensor, groups: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every pair of rows of one group, the first with the label and the second without, and each pair's share of
    its group, so that groups weigh the same whatever their size."""
    by: dict[int, tuple[list[int], list[int]]] = {}
    for i, (label, g) in enumerate(zip(y.tolist(), groups, strict=True)):
        by.setdefault(g, ([], []))[label < 0.5].append(i)
    pairs = [(i, j, 1 / (len(yes) * len(no))) for yes, no in by.values() for i in yes for j in no]
    first, second, share = zip(*pairs, strict=True) if pairs else ((), (), ())
    return torch.tensor(first, dtype=torch.long), torch.tensor(second, dtype=torch.long), torch.tensor(share)


def fit(x: torch.Tensor, mask: torch.Tensor, y: torch.Tensor, groups: Sequence[int], window: int | None = WINDOW,
        weighted: bool = True, loss: str = "pooled") -> Probe:  # fmt: skip
    """A probe of x [rows, tokens, features], zero past each reply's end, with one label per reply. Pooled, the loss
    of a reply is the cross-entropy of its levels, weighted by their softmax over its tokens, or evenly without
    weighted. With pairs, it is the pairwise logistic loss of the replies' scores, their levels weighted the same way,
    over every pair of replies of one group with and without the label; both adds the two. The weight decay is the one
    whose alarm tells best, as the loss asks, a fifth of the groups left out. Fits where x is."""
    assert loss in LOSSES, loss
    z, mask, told = x.to(torch.float32, copy=True), mask.to(x.device), y.to(x.device, torch.float32)
    first, second, share = (t.to(x.device) for t in paired(y, groups))
    tokens = mask.sum()
    mean = z.sum((0, 1)) / tokens
    z.sub_(mean).mul_(mask[..., None])
    spread = (sum((part**2).sum((0, 1)) for part in z.split(256)) / tokens).sqrt().clamp_min(1e-6)
    z.div_(spread)
    even = mask / mask.sum(1, keepdim=True)

    def solve(use: torch.Tensor, decay: float) -> torch.Tensor:
        among = share * use[first] if len(first) else share

        def fitted(w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            level = smooth(z @ w + b, mask, window)
            weight = torch.softmax(level.masked_fill(~mask, -torch.inf), 1) if weighted else even
            total = decay * (w**2).sum() / (2 * use.sum())
            if loss != "pairs":
                each = torch.nn.functional.binary_cross_entropy_with_logits(
                    level, told[:, None].expand_as(level), reduction="none"
                )
                total = total + ((weight * each).sum(1) * use).sum() / use.sum()
            if loss != "pooled" and float(among.sum()) > 0:
                score = (weight * level).sum(1)
                gaps = torch.nn.functional.softplus(score[second] - score[first])
                total = total + (gaps * among).sum() / among.sum()
            return total

        return minimised(fitted, z.shape[-1], z.device)

    out = left_out(groups).to(z.device)

    def apart(w: torch.Tensor) -> float:
        """How well the alarm tells the rows left out: pooled, its AUROC; with pairs, the share of their pairs it
        ranks right; with both, the mean of the two."""
        peak = smooth(z @ w, mask, window).masked_fill(~mask, -torch.inf).amax(1)
        pooled = auroc(peak[out].tolist(), told[out].bool().tolist()) or 0.0
        among = share * out[first] if len(first) else share
        won = (peak[first] > peak[second]).float() + 0.5 * (peak[first] == peak[second]).float()
        pairs = float((won * among).sum() / among.sum()) if float(among.sum()) > 0 else 0.0
        return {"pooled": pooled, "pairs": pairs, "both": (pooled + pairs) / 2}[loss]

    best = DECAYS[int(np.argmax([apart(solve((~out).float(), d)) for d in DECAYS]))]
    return Probe(mean, spread, solve(torch.ones_like(told), best), window, float(best))


@torch.no_grad()
def level(probe: Probe, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[rows, tokens] the probe's level at every token of x, where x is."""
    return smooth(probe.score(x), mask.to(x.device), probe.window)


def alarm(level: torch.Tensor, mask: torch.Tensor, cuts: Sequence[int | None]) -> torch.Tensor:
    """[rows, cuts] the highest level over each reply's first cut tokens, over all of them for None."""
    highest = level.masked_fill(~mask.to(level.device), -torch.inf).cummax(1).values
    return torch.stack([highest[:, min(c or highest.shape[1], highest.shape[1]) - 1] for c in cuts], 1).cpu()


def end(level: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[rows, 1] the level at each reply's last token."""
    return level.gather(1, mask.to(level.device).sum(1, keepdim=True) - 1).cpu()


def highest(level: torch.Tensor, mask: torch.Tensor, k: int = HIGHEST) -> torch.Tensor:
    """[rows] the mean of each reply's k highest levels, of all of them for a shorter reply: what a few high tokens
    move less than the highest one (arXiv 2604.14865)."""
    mask = mask.to(level.device)
    top = level.masked_fill(~mask, -torch.inf).topk(min(k, level.shape[1]), 1).values
    kept = torch.arange(top.shape[1], device=level.device)[None] < mask.sum(1, keepdim=True)
    return ((top.masked_fill(~kept, 0.0)).sum(1) / kept.sum(1).clamp_min(1)).cpu()


@torch.no_grad()
def yes_no(model: M.Model, texts: Sequence[str], size: int) -> list[float]:
    """How much likelier Yes is than No as the model's first word in answer to each text: the gap of their logits."""
    yes, no = (model.tok(word, add_special_tokens=False).input_ids[0] for word in ("Yes", "No"))
    out = torch.zeros(len(texts))
    for part, b in M.passes(model, [M.head(model, t) for t in texts], None, size):
        last = model.lm.lm_head(model.stack(input_ids=b.ids, attention_mask=b.mask).last_hidden_state[:, -1]).float()
        out[part] = (last[:, yes] - last[:, no]).cpu()
    return out.tolist()
