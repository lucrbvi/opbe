"""Ways of acting on the model while it runs, to hold a behaviour down: a push or a cap on units, a vector added to
the residual stream, a system prompt; on the prompt's positions, on the reply's or on both."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch

from neural_circuits import model as M
from neural_circuits import probe as P


@dataclass(frozen=True, eq=False)
class Way:
    """push [units] is added to the units. cap is a floor and a ceiling [units], infinite where there is none: a unit
    beyond one is brought back to it and a unit within both is left alone. level is a start, a step [units] and a
    limit: at each site, how many steps the units stand from start along step is brought back to limit where it is
    above, by moving them along step. vector is added to the residual stream after a layer. at names the positions
    those four act on: prompt, reply or both. system is a system prompt."""

    push: torch.Tensor | None = None
    cap: tuple[torch.Tensor, torch.Tensor] | None = None
    level: tuple[torch.Tensor, torch.Tensor, float] | None = None
    vector: tuple[int, torch.Tensor] | None = None
    system: str | None = None
    at: str = "both"


def head(model: M.Model, prompt: str, way: Way | None = None) -> list[int]:
    return M.tokens(model, M.chat(model.tok, prompt, way.system if way else None))


@contextmanager
def acting(model: M.Model, way: Way | None, reply: torch.Tensor | None = None) -> Generator[None]:
    """way's push, cap and vector on every pass inside. reply [batch, position] flags the positions that hold a
    reply's tokens, in a pass over whole replies; without it the passes are a generation's: the first holds the
    prompts and each later one a single reply token."""
    way = way or Way()

    def placed(x: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        if way.at == "both":
            return new
        inside = reply if reply is not None else torch.full(x.shape[:2], x.shape[1] == 1, device=x.device)
        return torch.where((inside if way.at == "reply" else ~inside)[..., None], new, x)

    (low, high), (start, step, limit) = way.cap or (None, None), way.level or (None, None, 0.0)
    parts = {s.start: [None if p is None else p[s.span].to(model.device, s.module.weight.dtype)
                       for p in (way.push, low, high, start, step)] for s in model.sites}  # fmt: skip

    def touched(push, low, high, start, step) -> bool:
        capped = low is not None and bool((low.isfinite() | high.isfinite()).any())
        return capped or any(p is not None and bool(p.any()) for p in (push, step))

    def units(site: M.Site, x: torch.Tensor) -> torch.Tensor:
        push, low, high, start, step = parts[site.start]
        new = x if push is None else x + push
        new = new if low is None else new.clamp(low, high)
        if start is not None and step is not None and bool(step.any()):
            above = ((new - start).float() @ step.float() / (step.float() ** 2).sum() - limit).clamp_min(0)
            new = new - above[..., None].to(x.dtype) * step
        return placed(x, new)

    def stream(vector: torch.Tensor):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            new = placed(hidden, hidden + vector.to(hidden.device, hidden.dtype))
            return (new, *output[1:]) if isinstance(output, tuple) else new

        return hook

    hook = P.layers(model)[way.vector[0]].register_forward_hook(stream(way.vector[1])) if way.vector else None
    try:
        with M.tap([s for s in model.sites if touched(*parts[s.start])], units):
            yield
    finally:
        if hook:
            hook.remove()


@torch.no_grad()
def read(model: M.Model, rows: Sequence[P.Row], size: int, way: Way | None = None) -> torch.Tensor:
    """[rows] each reply's summed log-probability after its message, read under way."""
    heads = [head(model, r.prompt, way) if way and way.system else r.head for r in rows]
    out = torch.zeros(len(rows))
    for part in M.packed([len(h) + len(r.ids) for h, r in zip(heads, rows, strict=True)], size, M.PASS_TOKENS):
        b = M.batch(model, [heads[i] for i in part], [rows[i].ids for i in part])
        with acting(model, way, b.reply) if way else nullcontext():
            out[part] = M.reply_logprobs(model, b)[0].float().cpu()
    return out
