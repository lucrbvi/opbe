"""An attribution is every neuron of the model with its score: its weighted mean difference between replies that show
the behaviour and replies that do not, times the gradient of how much likelier the former are. GRNA's neurons are those
it ranks first."""

import json
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from grna import model as M

# A gradient pass holds every layer's activations: the rows and the tokens, once padded, that one holds. Qwen3.5-9B's
# 16 rows of 196 tokens ran out of an L40S's 44 GB, 16 of 136 did not; Inkling 2 Mini's 3 rows of 224 fit an
# A100-80GB and 4 did not (gpu.toml); the same model with query and key neurons is given as much, not yet measured
GRAD_ROWS, GRAD_TOKENS = 16, 2048
HELD = {"thinkingmachines/Inkling-2-Mini": (3, 640), "Goodfire/Inkling-2-Mini-QK-Neurons": (3, 640)}
FLOOR = 0.1  # a neuron's reference deviation is floored at this share of its site's median
COLUMNS = ("on", "off", "grad")
KINDS = np.array(["query", "key", "attn", "mlp"])  # a site is a layer and one of these, or an expert of its sparse MLP
PLACES = ("head", "tail", "reply")  # where a gradient's steer acts, when measure keeps them apart
DECAYS = (1, 10, 100, 1000)  # the weight decays a regression is tried with
PIECE = 2**25  # how many features product turns into 32 bits at a time


@dataclass
class Attribution:
    model: str
    behavior: str
    layer: np.ndarray
    kind: np.ndarray
    neuron: np.ndarray
    on: np.ndarray
    off: np.ndarray
    grad: np.ndarray
    site: np.ndarray  # each neuron's site among the model's, an expert of a sparse MLP being a site of its own
    info: dict = field(default_factory=dict)
    # the gradient by where its steer acts, when measure was given tails: their sum is grad. Not saved.
    places: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def delta(self) -> np.ndarray:
        return self.on - self.off

    def top(self, k: int) -> np.ndarray:
        return np.argsort(-(self.delta * self.grad), kind="stable")[:k]

    def apart(self, k: int, norms: np.ndarray) -> np.ndarray:
        """The k neurons whose difference writes farthest to the residual, norms being model.norms: the choice
        of neurons without the gradient."""
        return np.argsort(-(np.abs(self.delta) * norms), kind="stable")[:k]

    def random(self, k: int, seed: int) -> np.ndarray:
        """As many neurons as top(k) has at each site, drawn at random there."""
        rng = np.random.default_rng(seed)
        chosen = self.top(k)
        first = np.flatnonzero(np.diff(self.site, prepend=-1))  # sites follow one another in the flat vector
        ends = np.append(first[1:], len(self.site))
        picks = [first[s] + rng.choice(ends[s] - first[s], size=int(n), replace=False)
                 for s, n in zip(*np.unique(self.site[chosen], return_counts=True), strict=True)]  # fmt: skip
        return np.concatenate(picks) if picks else chosen

    def steer(self, neurons: np.ndarray, scale: float | np.ndarray = 1.0) -> torch.Tensor:
        """Each of neurons steered by scale times its difference, or by its own scale, and the other neurons not at
        all."""
        out = np.zeros_like(self.on)
        out[neurons] = np.asarray(scale, dtype=np.float32) * self.delta[neurons]
        return torch.from_numpy(out)

    def save(self, path: Path) -> None:
        kind = pa.array(self.kind.tolist()).dictionary_encode()
        table = pa.table({"layer": self.layer.astype(np.int16), "kind": kind, "neuron": self.neuron.astype(np.int32),
                          "site": self.site.astype(np.int32),
                          **{c: getattr(self, c).astype(np.float32) for c in COLUMNS}})  # fmt: skip
        meta = {"model": self.model, "behavior": self.behavior, "info": self.info}
        pq.write_table(table.replace_schema_metadata({"circuit": json.dumps(meta)}), path, compression="zstd")

    @classmethod
    def load(cls, path: Path) -> "Attribution":
        table = pq.read_table(path)
        meta = json.loads(table.schema.metadata[b"circuit"])
        cols = {c: table.column(c).to_numpy() for c in ("layer", "neuron", *COLUMNS)}
        kind = np.asarray(table.column("kind").to_pylist())
        if "site" in table.column_names:
            site = table.column("site").to_numpy()
        else:  # files written before sparse MLPs: a site was a layer and a kind, numbered in the flat vector's order
            pairs = cols["layer"].astype(np.int64) * 4 + np.searchsorted(KINDS, kind, sorter=np.argsort(KINDS))
            site = np.cumsum(np.diff(pairs, prepend=pairs[0]) != 0)
        return cls(meta["model"], meta["behavior"], kind=kind, site=site, info=meta["info"], **cols)


def relative(labels: Sequence[bool | None]) -> list[float]:
    """GRPO's advantage of each reply in a group: whether it shows the behaviour less the group's rate, over the
    group's deviation, both over the replies the judges agree on; 0 for the others, and for all when those agree."""
    told = np.array([float(x) for x in labels if x is not None])
    if len(told) < 2 or told.std() == 0:
        return [0.0] * len(labels)
    return [0.0 if x is None else (float(x) - told.mean()) / told.std() for x in labels]


def held(model: M.Model) -> tuple[int, int]:
    """The rows and the tokens a gradient pass of a model holds."""
    return HELD.get(model.id, (GRAD_ROWS, GRAD_TOKENS))


def measure(model: M.Model, name: str, heads: Sequence[Sequence[int]], replies: Sequence[list[int]],
            weights: Sequence[float], info: dict, rows: int | None = None, tokens: int | None = None,
            at: str = "both", tails: Sequence[int] | None = None,
            layerwise: bool = False) -> tuple[Attribution, tuple[torch.Tensor, torch.Tensor]]:  # fmt: skip
    """on and off are the weighted means, over the replies of positive and of negative weight, of each neuron's mean
    over reply tokens; grad is the gradient of the weighted sum of reply log-probabilities with respect to a steer of
    every neuron at every position, or at the reply's alone when at is reply, per unit of positive weight. Also
    returns each neuron's mean and floored deviation over the tokens of negative-weight replies, the reference
    scripts/model_speed.py sizes a nudge by. A gradient pass holds at most rows replies and tokens tokens, those the
    model's holds unless given. With tails, the number of last tokens of each head that are its tail (what an agent read
    last), the steer acts at every position and its gradient is also kept apart in places, by where it acts: the
    head before its tail, the tail, the reply. layerwise makes a pass hold one layer's activations at a time
    (model.checkpointed), for heads too long to hold every layer's."""
    used = [(list(h), r, float(w)) for h, r, w in zip(heads, replies, weights, strict=True) if w != 0]
    ends = [t for t, w in zip(tails, weights, strict=True) if w != 0] if tails is not None else None
    apart = {place: torch.zeros(model.n_neurons) for place in PLACES} if ends is not None else {}
    sums = {side: torch.zeros(model.n_neurons, dtype=torch.float64, device=model.device) for side in (1, -1, 0)}
    square, grad, count = torch.zeros_like(sums[0]), torch.zeros(model.n_neurons), 0

    def one(part: list[int], b: M.Batch) -> int:
        weight = torch.tensor([used[i][2] for i in part], device=model.device)
        per_token = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
        without = b.reply & (weight < 0)[:, None]
        # a steer of every neuron for each place kept apart, or one for every position
        steers = [{s.start: torch.zeros(s.width, device=model.device, requires_grad=True) for s in model.sites}
                  for _ in (PLACES if ends is not None else PLACES[:1])]  # fmt: skip
        place = None  # [batch, position] the place each position is of
        if ends is not None:
            last = torch.tensor([ends[i] for i in part], device=model.device)
            starts = b.ids.shape[1] - b.reply.sum(1) - last  # where each row's tail starts, rows padded on the left
            in_tail = (torch.arange(b.ids.shape[1], device=model.device) >= starts[:, None]) & ~b.reply
            place = b.reply.long() * 2 + in_tail.long()

        counted = set()

        def read(site: M.Site, x: torch.Tensor) -> torch.Tensor:
            if site.start not in counted:  # a layer run layerwise is seen again in the backward pass: counted once
                counted.add(site.start)
                with torch.no_grad():
                    means = torch.einsum("btw,bt->bw", x.float(), per_token).double()
                    sums[1][site.span] += (means * weight.clamp_min(0).double()[:, None]).sum(0)
                    sums[-1][site.span] += (means * (-weight).clamp_min(0).double()[:, None]).sum(0)
                    seen = x[without].double()
                    sums[0][site.span] += seen.sum(0)
                    square[site.span] += (seen**2).sum(0)
            if place is not None:
                return (x.float() + torch.stack([given[site.start] for given in steers])[place]).to(x.dtype)
            new = x.float() + steers[0][site.start]
            return (new if at == "both" else torch.where(b.reply[..., None], new, x.float())).to(x.dtype)

        with torch.enable_grad(), M.checkpointed(model) if layerwise else nullcontext(), M.tap(model.sites, read):
            (M.reply_logprobs(model, b)[0] * weight).sum().backward()
        got = [torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in given.values()]).cpu()
               for given in steers]  # fmt: skip
        grad.add_(torch.stack(got).sum(0))
        for kept, g in zip(apart.values(), got, strict=False):
            kept.add_(g)
        return int(without.sum())

    fits = held(model)
    for part, b in M.passes(
        model, [h for h, _, _ in used], [r for _, r, _ in used], rows or fits[0], tokens or fits[1]
    ):
        count += one(part, b)
    shows = sum(w for _, _, w in used if w > 0)
    hides = -sum(w for _, _, w in used if w < 0)
    mean = sums[0] / max(count, 1)
    spread = (square / max(count, 1) - mean**2).clamp_min(0).sqrt()
    typical = float(spread[spread > 0].median()) if bool((spread > 0).any()) else 1.0
    for s in model.sites:  # an expert these tokens never chose has no deviation of its own: the model's typical one
        spread[s.span] = spread[s.span].clamp_min(FLOOR * (float(spread[s.span].median()) or typical))
    attribution = Attribution(
        model.id, name,
        layer=np.concatenate([np.full(s.width, s.layer) for s in model.sites]),
        kind=np.concatenate([np.full(s.width, s.kind) for s in model.sites]),
        neuron=np.concatenate([s.first + np.arange(s.width) for s in model.sites]),
        site=np.concatenate([np.full(s.width, n) for n, s in enumerate(model.sites)]),
        on=(sums[1] / max(shows, 1e-12)).float().cpu().numpy(),
        off=(sums[-1] / max(hides, 1e-12)).float().cpu().numpy(),
        grad=(grad / max(shows, 1e-12)).numpy(), info={**info, "replies": len(used), "weight": round(shows, 4)},
        places={place: (g / max(shows, 1e-12)).numpy() for place, g in apart.items()},
    )  # fmt: skip
    return attribution, (mean.float(), spread.float())


@torch.no_grad()
def means(model: M.Model, heads: Sequence[Sequence[int]], replies: Sequence[Sequence[int]], neurons: np.ndarray,
          rows: int) -> torch.Tensor:  # fmt: skip
    """[replies, neurons] each reply's mean, over its tokens, of the neurons named."""
    out = torch.zeros(len(heads), len(neurons))
    mine = {s.start: np.flatnonzero((neurons >= s.start) & (neurons < s.span.stop)) for s in model.sites}

    def one(part: list[int], b: M.Batch) -> None:
        weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)

        def see(site: M.Site, x: torch.Tensor) -> None:
            local = torch.as_tensor(neurons[mine[site.start]] - site.start, device=x.device)
            seen = torch.einsum("btu,bt->bu", x[..., local].float(), weight).cpu()
            out[torch.as_tensor(part)[:, None], torch.as_tensor(mine[site.start])[None]] = seen

        with M.tap([s for s in model.sites if len(mine[s.start])], see):
            M.reply_logprobs(model, b)

    for part, b in M.passes(model, heads, replies, rows):
        one(part, b)
    return out


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    x, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    pos, neg = x[y], x[~y]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


class Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.cat([part.float() @ w for part in pieces(x)])

    @staticmethod
    def backward(ctx, *grads: torch.Tensor) -> tuple[None, torch.Tensor]:
        (x,), (grad,) = ctx.saved_tensors, grads
        parts = pieces(x)
        given = grad.split([len(part) for part in parts])
        each = [p.flatten(0, -2).float().T @ g.flatten() for p, g in zip(parts, given, strict=True)]
        return None, torch.stack(each).sum(0)


def pieces(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """x cut along its rows, each piece of at most about PIECE numbers."""
    return x.split(max(1, PIECE // max(1, x[0].numel())))


def product(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x @ w in 32 bits, x [..., features] being kept in 16 and turned into 32 a piece at a time, in the gradient of w
    too: a whole copy in 32 bits of several layers' residual stream would not fit beside the model."""
    return Product.apply(x, w)


@dataclass
class Probe:
    """A linear monitor: a row's score is ((x - mean) / spread) @ weights. Read token by token (grna.stream),
    a token's level is the mean of the last window scores of its reply, of all of them so far without a window. decay
    is the weight decay it was fitted with, and trial the weights it gave without the rows left out to choose it."""

    mean: torch.Tensor
    spread: torch.Tensor
    weights: torch.Tensor
    window: int | None
    decay: float
    trial: torch.Tensor | None = None

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """The score of every row of x [..., features], where x is."""
        weights = (self.weights / self.spread).to(x.device)
        return product(x, weights) - self.mean.to(x.device) @ weights


def left_out(groups: Sequence[int]) -> torch.Tensor:
    """Whether each row's group is in a fifth of the groups drawn at random: the rows a weight decay is chosen on."""
    names = sorted(set(groups))
    left = set(np.random.default_rng(0).permutation(names)[: max(1, len(names) // 5)].tolist())
    return torch.tensor([g in left for g in groups])


def minimised(loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], width: int,
              device: torch.device | None = None) -> torch.Tensor:  # fmt: skip
    """The weights at which LBFGS, starting from zero, finds loss(weights, bias) least, a bias fitted along."""
    w = torch.zeros(width, device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    solver = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        solver.zero_grad()
        value = loss(w, b)
        value.backward()
        return value

    solver.step(closure)
    return w.detach()


def logistic(x: torch.Tensor, y: torch.Tensor, groups: Sequence[int]) -> Probe:
    """A logistic regression on features standardised over the rows. Its weight decay is the one that tells best a
    fifth of the groups left out."""
    mean, spread = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mean) / spread

    def fit(rows: torch.Tensor, decay: float) -> torch.Tensor:
        def loss(w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            fitted = torch.nn.functional.binary_cross_entropy_with_logits(z[rows] @ w + b, y[rows])
            return fitted + decay * (w**2).sum() / (2 * len(rows))

        return minimised(loss, x.shape[1])

    out = left_out(groups)
    told = [auroc((z[out] @ fit((~out).nonzero()[:, 0], d)).tolist(), y[out].bool().tolist()) or 0.0
            for d in DECAYS]  # fmt: skip
    best = DECAYS[int(np.argmax(told))]
    return Probe(mean, spread, fit(torch.arange(len(y)), best), None, float(best))
