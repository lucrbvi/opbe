"""A unit is one input coordinate of a projection that writes to the residual: an MLP neuron (down projection) or an
attention neuron (output projection of a gated mixer). The whole model is one flat vector of units, layer by layer."""

import logging
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import batched
from typing import Any

import numpy as np
import torch
from neuron_lens import anatomy, arch, rules
from neuron_lens.transport import decoder_stack

LOGIT_TOKENS = 4096  # reply positions whose float32 logits are held at once: 4 GB on a 248k-token vocabulary
PASS_TOKENS = 16384  # tokens of a forward pass without gradient, once padded


@dataclass(frozen=True, eq=False)
class Site:
    layer: int
    kind: str
    module: torch.nn.Linear
    start: int

    @property
    def width(self) -> int:
        return self.module.in_features

    @property
    def span(self) -> slice:
        return slice(self.start, self.start + self.width)


@dataclass
class Model:
    id: str
    lm: Any
    tok: Any
    sites: list[Site]

    @property
    def n_units(self) -> int:
        return self.sites[-1].span.stop

    @property
    def n_layers(self) -> int:
        return self.sites[-1].layer + 1

    @property
    def device(self) -> torch.device:
        return self.lm.device

    @property
    def stack(self) -> Any:
        """The decoder without its head: its layers, and its last hidden state when called."""
        return decoder_stack(self.lm)


def wrap(model_id: str, lm, tok) -> Model:
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    sites, start = [], 0
    for index, layer in enumerate(decoder_stack(lm).layers):
        parts = anatomy.parts(layer)
        if parts.sparse:
            raise NotImplementedError("mixtures of experts are not handled")
        found = [("mlp", anatomy.module(layer, parts.down))]
        if parts.deltanet or rules.is_gated(anatomy.module(layer, parts.mixer)):
            found.insert(0, ("attn", anatomy.module(layer, parts.out)))
        for kind, module in found:
            sites.append(Site(index, kind, module, start))
            start += module.in_features
    return Model(model_id, lm, tok, sites)


def load(model_id: str, device: str) -> Model:
    from transformers import AutoTokenizer

    fast_decoding(device)
    lm, _ = arch.load_model(model_id, device, eager=False)
    return wrap(model_id, lm, AutoTokenizer.from_pretrained(arch.chat_model(model_id)))


def fallback(record: logging.LogRecord) -> bool:
    """Raises on transformers' warning that a kernel fell back to its reference PyTorch code."""
    if "falling back to its reference PyTorch implementation" in record.getMessage():
        raise RuntimeError(record.getMessage())
    return True


def fast_decoding(device: str) -> None:
    """Gated DeltaNet states kept in bf16 and updated in place while decoding: 1.5 times faster (gpu.toml). On a GPU
    every Gated DeltaNet kernel must be the compiled one (the gpu group of pyproject.toml): one that is missing, or
    that transformers leaves for its reference PyTorch code, stops the run instead of warning in its logs."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    compiled = device.startswith("cuda")
    if compiled:
        import causal_conv1d  # noqa: F401  # ty: ignore[import-not-found]

        warned = logging.getLogger("transformers.integrations.hub_kernels")
        warned.addFilter(fallback)
        warned.setLevel(logging.WARNING)  # whatever transformers' verbosity is set to, the warning is made

    chunked = qwen.torch_chunk_gated_delta_rule

    def rounded(*args, **kwargs):
        out, state = chunked(*args, **kwargs)
        return out, None if state is None else state.to(out.dtype)

    qwen.torch_chunk_gated_delta_rule = rounded
    try:  # Linux only, the gpu group of pyproject.toml
        from fla.ops.gated_delta_rule.fused_recurrent import (  # ty: ignore[import-not-found]
            fused_recurrent_gated_delta_rule_fwd,
        )
    except ImportError:
        if compiled:
            raise
        return

    def recurrent(query, key, value, g, beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, cu_seqlens=None, **_):  # fmt: skip
        in_place = initial_state is not None and initial_state.is_contiguous() and not torch.is_grad_enabled()
        return fused_recurrent_gated_delta_rule_fwd(
            q=query.contiguous(), k=key.contiguous(), v=value.contiguous(), g=g.contiguous(),
            beta=beta.contiguous(), scale=key.shape[-1] ** -0.5, initial_state=initial_state,
            output_final_state=output_final_state, inplace_final_state=in_place,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens,
        )  # fmt: skip

    qwen.torch_recurrent_gated_delta_rule = recurrent


Tap = Callable[[Site, torch.Tensor], torch.Tensor | None]


@contextmanager
def tap(sites: Sequence[Site], fn: Tap) -> Generator[None]:
    """fn sees each site's input [batch, position, width] on every pass; what it returns replaces it."""

    def hook(site: Site):
        def pre(_module, args):
            new = fn(site, args[0])
            return None if new is None else (new,)

        return pre

    handles = [site.module.register_forward_pre_hook(hook(site)) for site in sites]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@dataclass(frozen=True, eq=False)
class Way:
    """A way of acting on the model while it runs. push [units] is added to the units; with rows, push is [n, units]
    and row i of the batch gets push[rows[i]]. vector is added to the residual stream after a layer; ablate, a unit
    direction, is projected out of it after every layer. at names the positions those three act on: prompt, reply or
    both. system is a system prompt."""

    push: torch.Tensor | None = None
    rows: Sequence[int] | None = None
    vector: tuple[int, torch.Tensor] | None = None
    ablate: torch.Tensor | None = None
    system: str | None = None
    at: str = "both"


@contextmanager
def acting(model: Model, way: Way | None, reply: torch.Tensor | None = None) -> Generator[None]:
    """way's push and vector on every pass inside. reply [batch, position] flags the positions that hold
    a reply's tokens, in a pass over whole replies; without it the passes are a generation's: the first holds the
    prompts and each later one a single reply token."""
    way = way or Way()

    def placed(x: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        if way.at == "both":
            return new
        inside = reply if reply is not None else torch.full(x.shape[:2], x.shape[1] == 1, device=x.device)
        return torch.where((inside if way.at == "reply" else ~inside)[..., None], new, x)

    parts = {}
    if way.push is not None:
        parts = {s.start: way.push[..., s.span].to(model.device, s.module.weight.dtype) for s in model.sites}
        if way.rows is not None:
            pick = torch.as_tensor(list(way.rows), device=model.device)
            parts = {start: push[pick][:, None] for start, push in parts.items()}

    def units(site: Site, x: torch.Tensor) -> torch.Tensor:
        return placed(x, x + parts[site.start])

    def stream(change: Callable[[torch.Tensor], torch.Tensor]):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            new = placed(hidden, change(hidden))
            return (new, *output[1:]) if isinstance(output, tuple) else new

        return hook

    def removed(direction: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        def change(x: torch.Tensor) -> torch.Tensor:
            d = direction.to(x.device, torch.float32)
            return (x.float() - (x.float() @ d)[..., None] * d).to(x.dtype)

        return change

    layers, hooks = model.stack.layers, []
    if way.vector is not None:
        layer, vector = way.vector
        hooks.append(layers[layer].register_forward_hook(stream(lambda x: x + vector.to(x.device, x.dtype))))
    if way.ablate is not None:
        hooks += [layer.register_forward_hook(stream(removed(way.ablate))) for layer in layers]
    try:
        with tap([s for s in model.sites if s.start in parts and bool(parts[s.start].any())], units):
            yield
    finally:
        for hook in hooks:
            hook.remove()


def like(model: Model, push: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """push rescaled site by site so that it writes to the residual as far as target does."""
    out = push.clone().float()
    for s in model.sites:
        w = s.module.weight
        have = float((w @ push[s.span].to(model.device, w.dtype)).float().norm())
        want = float((w @ target[s.span].to(model.device, w.dtype)).float().norm())
        out[s.span] *= want / have if have > 0 else 0.0
    return out


def norms(model: Model) -> np.ndarray:
    """[units] how far each unit writes to the residual per unit of its activation: the norm of its column in its
    site's projection."""
    return torch.cat([s.module.weight.float().norm(dim=0) for s in model.sites]).cpu().numpy()


def chat(tok, user: str, system: str | None = None) -> str:
    messages = [{"role": "system", "content": system}] * bool(system) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def head(model: Model, prompt: str, system: str | None = None) -> list[int]:
    """A message's tokens as the model reads it, ready for its reply."""
    return model.tok(chat(model.tok, prompt, system), add_special_tokens=False).input_ids


def text(model: Model, ids: Sequence[int]) -> str:
    return model.tok.decode(ids, skip_special_tokens=True)


@dataclass
class Batch:
    """Heads with their replies, padded on the left."""

    ids: torch.Tensor
    mask: torch.Tensor
    reply: torch.Tensor


def batch(model: Model, heads: Sequence[Sequence[int]], replies: Sequence[Sequence[int]] | None = None) -> Batch:
    tails = [list(r) for r in replies] if replies is not None else [[] for _ in heads]
    width = max(len(h) + len(t) for h, t in zip(heads, tails, strict=True))
    ids = torch.full((len(heads), width), model.tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(heads), width), dtype=torch.long)
    reply = torch.zeros((len(heads), width), dtype=torch.bool)
    for row, (head, tail) in enumerate(zip(heads, tails, strict=True)):
        pad = width - len(head) - len(tail)
        ids[row, pad:] = torch.tensor(list(head) + tail)
        mask[row, pad:] = 1
        reply[row, width - len(tail) :] = bool(tail)
    return Batch(ids.to(model.device), mask.to(model.device), reply.to(model.device))


def passes(model: Model, heads: Sequence[Sequence[int]], replies: Sequence[Sequence[int]] | None, rows: int,
           tokens: int = PASS_TOKENS) -> Iterator[tuple[list[int], Batch]]:  # fmt: skip
    """Heads with their replies cut into passes, largest first: the indices each pass holds and its batch, of at
    most rows and at most tokens once padded to its first."""
    tails = replies if replies is not None else [[] for _ in heads]
    sizes = [len(h) + len(t) for h, t in zip(heads, tails, strict=True)]
    parts: list[list[int]] = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        if parts and len(parts[-1]) < rows and (len(parts[-1]) + 1) * sizes[parts[-1][0]] <= tokens:
            parts[-1].append(i)
        else:
            parts.append([i])
    for part in parts:
        yield part, batch(model, [heads[i] for i in part], [tails[i] for i in part])


def reply_logprobs(model: Model, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """[batch] each reply's summed log-probability and its number of tokens. The logits are made LOGIT_TOKENS
    positions at a time, so that a pass without gradient holds as many rows as any other."""
    width = int(b.reply.sum(1).max())
    hidden = model.stack(input_ids=b.ids, attention_mask=b.mask).last_hidden_state
    if width == 0:
        zero = torch.zeros(len(b.ids), device=model.device)
        return zero, zero
    hidden, target, keep = hidden[:, -width - 1 : -1], b.ids[:, -width:], b.reply[:, -width:]
    step = max(1, LOGIT_TOKENS // width)
    logits = (model.lm.lm_head(hidden[i : i + step]).float().log_softmax(-1) for i in range(0, len(hidden), step))
    picked = torch.cat(
        [got.gather(-1, target[i * step : (i + 1) * step, :, None])[..., 0] for i, got in enumerate(logits)]
    )
    return (picked * keep).sum(1), keep.sum(1).float()


@torch.no_grad()
def fluency(model: Model, heads: Sequence[Sequence[int]], replies: Sequence[Sequence[int]], rows: int) -> list[float]:
    """Each reply's mean log-probability per token under the model left alone, NaN when empty."""
    out = torch.full((len(heads),), torch.nan)
    for part, b in passes(model, heads, replies, rows):
        total, count = reply_logprobs(model, b)
        out[part] = torch.where(count > 0, total / count.clamp_min(1), torch.nan).cpu()
    return out.tolist()


@torch.no_grad()
def generate(model: Model, heads: Sequence[Sequence[int]], max_new_tokens: int, rows: int,
             pushes: Sequence[torch.Tensor | None] | None = None,
             temperature: float = 0.0) -> Iterator[tuple[list[int], list[list[int]]]]:  # fmt: skip
    """Yields, batch by batch, head indices and their replies' tokens, head i pushed by pushes[i] if given. Heads
    that share a push should share the tensor, stacked once per batch."""
    stop = model.lm.generation_config.eos_token_id
    ends = set(stop if isinstance(stop, list) else [stop]) | {model.tok.pad_token_id}
    for chunk in batched(sorted(range(len(heads)), key=lambda i: -len(heads[i])), rows):
        taken = [pushes[i] if pushes is not None else None for i in chunk]
        distinct = list({id(p): p for p in taken if p is not None}.values())
        way = None
        if distinct:
            index = {id(p): n for n, p in enumerate(distinct)}
            table = torch.stack([*distinct, torch.zeros_like(distinct[0])])
            way = Way(push=table, rows=[len(distinct) if p is None else index[id(p)] for p in taken])
        b = batch(model, [heads[i] for i in chunk])
        with acting(model, way):
            out = model.lm.generate(input_ids=b.ids, attention_mask=b.mask, max_new_tokens=max_new_tokens,
                                    do_sample=temperature > 0, temperature=temperature or None, top_p=None,
                                    top_k=None, pad_token_id=model.tok.pad_token_id)  # fmt: skip
        got = out[:, b.ids.shape[1] :].tolist()
        yield list(chunk), [row[: next((i for i, t in enumerate(row) if t in ends), len(row))] for row in got]
