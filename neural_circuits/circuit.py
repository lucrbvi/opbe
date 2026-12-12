"""A circuit is every unit of the model ranked by grad: its mean difference between the replies that show the
behaviour and those that do not (to the same prompts), times the gradient of how much likelier the former are."""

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

    def push(self, units: np.ndarray, scale: float = 1.0) -> torch.Tensor:
        out = np.zeros_like(self.on)
        out[units] = scale * self.delta[units]
        return torch.from_numpy(out)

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
    """GRPO's advantage of each reply to one prompt: whether it shows the behaviour, less the mean over the replies
    the judges agree on, over their standard deviation; 0 for the others, and for all when those all agree."""
    told = np.array([float(x) for x in labels if x is not None])
    if len(told) < 2 or told.std() == 0:
        return [0.0] * len(labels)
    return [0.0 if x is None else (float(x) - told.mean()) / told.std() for x in labels]


def measure(model: M.Model, name: str, heads: Sequence[str | Sequence[int]], replies: Sequence[list[int]],
            weights: Sequence[float], info: dict) -> tuple[Circuit, tuple[torch.Tensor, torch.Tensor]]:  # fmt: skip
    """The circuit of replies weighted by how much more they show the behaviour than the other replies to their
    prompt: positive weights for those that show it, negative for those that do not, a pair being 1 and -1. on and
    off are the weighted means of each side's mean over its reply tokens, and grad the gradient of the weighted sum
    of the replies' log-probabilities, per unit of positive weight, with respect to a push of every unit at every
    position. Also each unit's mean and floored deviation over the tokens of the replies with a negative weight, the
    reference the explorer reads units against. A head is a prompt as text or as tokens."""
    rows = [(h, r, float(w)) for h, r, w in zip(heads, replies, weights, strict=True) if w != 0]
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

    for part in M.packed([len(M.tokens(model, h)) + len(r) for h, r, _ in rows], GRAD_ROWS, GRAD_TOKENS):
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
