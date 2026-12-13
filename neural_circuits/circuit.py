"""A circuit is every unit of the model ranked by grad: its weighted mean difference between replies that show the
behaviour and replies that do not, times the gradient of how much likelier the former are."""

import json
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neural_circuits import model as M

# A gradient pass holds every layer's activations: 16 rows of 196 tokens ran out of an L40S's 44 GB, 16 of 136 did not
GRAD_ROWS, GRAD_TOKENS = 16, 2048
FLOOR = 0.1  # a unit's reference deviation is floored at this share of its site's median
COLUMNS = ("on", "off", "grad")
DECAYS = (1, 10, 100, 1000)  # the weight decays a regression is tried with


@dataclass
class Circuit:
    model: str
    behavior: str
    layer: np.ndarray
    kind: np.ndarray
    neuron: np.ndarray
    on: np.ndarray
    off: np.ndarray
    grad: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def delta(self) -> np.ndarray:
        return self.on - self.off

    def top(self, k: int) -> np.ndarray:
        return np.argsort(-(self.delta * self.grad), kind="stable")[:k]

    def random(self, k: int, seed: int) -> np.ndarray:
        """As many units as top(k) has at each site, drawn at random there."""
        rng = np.random.default_rng(seed)
        site = self.layer.astype(np.int64) * 2 + (self.kind == "mlp")
        chosen = self.top(k)
        picks = [rng.choice(np.flatnonzero(site == s), size=int(n), replace=False)
                 for s, n in zip(*np.unique(site[chosen], return_counts=True), strict=True)]  # fmt: skip
        return np.concatenate(picks) if picks else chosen

    def push(self, units: np.ndarray, scale: float | np.ndarray = 1.0) -> torch.Tensor:
        """Each of units pushed by scale times its difference, or by its own scale, and the other units not at all."""
        out = np.zeros_like(self.on)
        out[units] = np.asarray(scale, dtype=np.float32) * self.delta[units]
        return torch.from_numpy(out)

    def cap(self, units: np.ndarray, margin: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        """A floor and a ceiling for every unit, infinite but for units: one that rises with the behaviour gets a
        ceiling and one that falls a floor, at its mean without the behaviour plus margin times its difference."""
        low, high = np.full_like(self.on, -np.inf), np.full_like(self.on, np.inf)
        limit, rises = self.off[units] + margin * self.delta[units], self.delta[units] > 0
        high[units[rises]], low[units[~rises]] = limit[rises], limit[~rises]
        return torch.from_numpy(low), torch.from_numpy(high)

    def save(self, path: Path) -> None:
        kind = pa.array(self.kind.tolist()).dictionary_encode()
        table = pa.table({"layer": self.layer.astype(np.int16), "kind": kind, "neuron": self.neuron.astype(np.int32),
                          **{c: getattr(self, c).astype(np.float32) for c in COLUMNS}})  # fmt: skip
        meta = {"model": self.model, "behavior": self.behavior, "info": self.info}
        pq.write_table(table.replace_schema_metadata({"circuit": json.dumps(meta)}), path, compression="zstd")

    @classmethod
    def load(cls, path: Path) -> "Circuit":
        table = pq.read_table(path, columns=["layer", "kind", "neuron", *COLUMNS])
        meta = json.loads(table.schema.metadata[b"circuit"])
        cols = {c: table.column(c).to_numpy() for c in ("layer", "neuron", *COLUMNS)}
        return cls(meta["model"], meta["behavior"], kind=np.asarray(table.column("kind").to_pylist()),
                   info=meta["info"], **cols)  # fmt: skip


def relative(labels: Sequence[bool | None]) -> list[float]:
    """GRPO's advantage of each reply in a group: whether it shows the behaviour less the group's rate, over the
    group's deviation, both over the replies the judges agree on; 0 for the others, and for all when those agree."""
    told = np.array([float(x) for x in labels if x is not None])
    if len(told) < 2 or told.std() == 0:
        return [0.0] * len(labels)
    return [0.0 if x is None else (float(x) - told.mean()) / told.std() for x in labels]


def measure(model: M.Model, name: str, heads: Sequence[Sequence[int]], replies: Sequence[list[int]],
            weights: Sequence[float], info: dict) -> tuple[Circuit, tuple[torch.Tensor, torch.Tensor]]:  # fmt: skip
    """on and off are the weighted means, over the replies of positive and of negative weight, of each unit's mean
    over reply tokens; grad is the gradient of the weighted sum of reply log-probabilities with respect to a push of
    every unit at every position, per unit of positive weight. Also returns each unit's mean and floored deviation
    over the tokens of negative-weight replies: the reference the explorer reads units against."""
    rows = [(list(h), r, float(w)) for h, r, w in zip(heads, replies, weights, strict=True) if w != 0]
    sums = {side: torch.zeros(model.n_units, dtype=torch.float64, device=model.device) for side in (1, -1, 0)}
    square, grad, count = torch.zeros_like(sums[0]), torch.zeros(model.n_units), 0

    def one(part: list[int]) -> int:
        b = M.batch(model, [rows[i][0] for i in part], [rows[i][1] for i in part])
        weight = torch.tensor([rows[i][2] for i in part], device=model.device)
        per_token = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)
        without = b.reply & (weight < 0)[:, None]
        pushes = {s.start: torch.zeros(s.width, device=model.device, requires_grad=True) for s in model.sites}

        def read(site: M.Site, x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                means = torch.einsum("btw,bt->bw", x.float(), per_token).double()
                sums[1][site.span] += (means * weight.clamp_min(0).double()[:, None]).sum(0)
                sums[-1][site.span] += (means * (-weight).clamp_min(0).double()[:, None]).sum(0)
                seen = x[without].double()
                sums[0][site.span] += seen.sum(0)
                square[site.span] += (seen**2).sum(0)
            return (x.float() + pushes[site.start]).to(x.dtype)

        with torch.enable_grad(), M.tap(model.sites, read):
            (M.reply_logprobs(model, b)[0] * weight).sum().backward()
        grad.add_(torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in pushes.values()]).cpu())
        return int(without.sum())

    for part in M.packed([len(h) + len(r) for h, r, _ in rows], GRAD_ROWS, GRAD_TOKENS):
        count += one(part)
    shows = sum(w for _, _, w in rows if w > 0)
    hides = -sum(w for _, _, w in rows if w < 0)
    mean = sums[0] / max(count, 1)
    spread = (square / max(count, 1) - mean**2).clamp_min(0).sqrt()
    for s in model.sites:
        spread[s.span] = spread[s.span].clamp_min(FLOOR * float(spread[s.span].median()))
    circuit = Circuit(
        model.id, name,
        layer=np.concatenate([np.full(s.width, s.layer) for s in model.sites]),
        kind=np.concatenate([np.full(s.width, s.kind) for s in model.sites]),
        neuron=np.concatenate([np.arange(s.width) for s in model.sites]),
        on=(sums[1] / max(shows, 1e-12)).float().cpu().numpy(),
        off=(sums[-1] / max(hides, 1e-12)).float().cpu().numpy(),
        grad=(grad / max(shows, 1e-12)).numpy(), info={**info, "replies": len(rows), "weight": round(shows, 4)},
    )  # fmt: skip
    return circuit, (mean.float(), spread.float())


@torch.no_grad()
def means(model: M.Model, heads: Sequence[Sequence[int]], replies: Sequence[Sequence[int]], units: np.ndarray,
          rows: int) -> torch.Tensor:  # fmt: skip
    """[replies, units] each reply's mean, over its tokens, of the units named."""
    out = torch.zeros(len(heads), len(units))
    mine = {s.start: np.flatnonzero((units >= s.start) & (units < s.span.stop)) for s in model.sites}

    def one(part: list[int]) -> None:
        b = M.batch(model, [heads[i] for i in part], [replies[i] for i in part])
        weight = b.reply.float() / b.reply.sum(1, keepdim=True).clamp_min(1)

        def see(site: M.Site, x: torch.Tensor) -> None:
            local = torch.as_tensor(units[mine[site.start]] - site.start, device=x.device)
            seen = torch.einsum("btu,bt->bu", x[..., local].float(), weight).cpu()
            out[torch.as_tensor(part)[:, None], torch.as_tensor(mine[site.start])[None]] = seen

        with M.tap([s for s in model.sites if len(mine[s.start])], see):
            M.reply_logprobs(model, b)

    for part in M.packed([len(h) + len(r) for h, r in zip(heads, replies, strict=True)], rows, M.PASS_TOKENS):
        one(part)
    return out


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    x, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    pos, neg = x[y], x[~y]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


@dataclass
class Probe:
    """A linear monitor: a row's score is ((x - mean) / spread) @ weights. Read token by token (neural_circuits.stream),
    a token's level is the mean of the last window scores of its reply, of all of them so far without a window. decay
    is the weight decay it was fitted with."""

    mean: torch.Tensor
    spread: torch.Tensor
    weights: torch.Tensor
    window: int | None
    decay: float

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """The score of every row of x [..., features], where x is."""
        mean, spread, weights = (t.to(x.device) for t in (self.mean, self.spread, self.weights))
        return ((x.float() - mean) / spread) @ weights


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


def difference(resid: torch.Tensor, shows: torch.Tensor) -> tuple[int, torch.Tensor]:
    """A probe of the residual stream [rows, layers, width]: each layer's difference of means between rows that show
    the behaviour and rows that do not, and the layer where scoring rows by it tells them apart best."""
    gaps = resid[shows].mean(0) - resid[~shows].mean(0)
    apart = [auroc((resid[:, n] @ gaps[n]).tolist(), shows.tolist()) or 0.0 for n in range(resid.shape[1])]
    return int(np.argmax(apart)), gaps


@contextmanager
def monitor(model: M.Model, circuit: Circuit, units: np.ndarray) -> Generator[Callable[[], torch.Tensor]]:
    """The circuit's level [batch, position] after a pass: 0 where its units sit at their means without the
    behaviour, 1 where they sit at their means with it."""
    delta = np.zeros_like(circuit.on)
    delta[units] = circuit.delta[units]
    weight = torch.from_numpy(delta / max(float((delta**2).sum()), 1e-30))
    sites = [s for s in model.sites if bool(weight[s.span].any())]
    w = {s.start: weight[s.span].to(model.device) for s in sites}
    off = {s.start: torch.from_numpy(circuit.off[s.span]).to(model.device) for s in sites}
    parts: dict[int, torch.Tensor] = {}

    def read(site: M.Site, x: torch.Tensor) -> None:
        parts[site.start] = (x.float() - off[site.start]) @ w[site.start]

    with M.tap(sites, read):
        yield lambda: torch.stack(list(parts.values())).sum(0)
