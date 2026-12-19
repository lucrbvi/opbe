"""A neuron is one coordinate the model computes that Neuron Lens reads as one: an input coordinate of a projection
that writes to the residual, an MLP neuron (down projection) or an attention neuron (output projection of a gated
mixer); or a query neuron of a Gated DeltaNet layer, one channel of its keys (kind key) or of its queries (kind
query), read after its convolution and SiLU, before the L2 norm. The whole model is one flat vector of neurons, layer by
layer, in the order a layer computes them: queries, keys, attention neurons, MLP neurons."""

import logging
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any

import numpy as np
import torch
from neuron_lens import anatomy, arch, rules
from neuron_lens.transport import decoder_stack

LOGIT_TOKENS = 4096  # reply positions whose float32 logits are held at once: 4 GB on a 248k-token vocabulary
PASS_TOKENS = 16384  # tokens of a forward pass without gradient, once padded


WRITERS = ("attn", "mlp")  # the kinds whose neurons are the input of a projection that writes to the residual
QUERIES = ("query", "key")  # a Gated DeltaNet's query neurons, its convolution's output channels


@dataclass(frozen=True, eq=False)
class Site:
    """A layer's neurons of one kind. module is the projection whose input they are, or for queries and keys the Gated
    DeltaNet mixer, whose convolution's output holds them from channel offset on."""

    layer: int
    kind: str
    module: Any
    start: int
    width: int
    offset: int = 0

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
    def n_neurons(self) -> int:
        return self.sites[-1].span.stop

    @property
    def n_layers(self) -> int:
        return self.sites[-1].layer + 1

    @property
    def device(self) -> torch.device:
        return self.lm.device

    @property
    def hidden(self) -> int:
        """The residual stream's width."""
        return next(s for s in self.sites if s.kind == "mlp").module.out_features

    @property
    def dtype(self) -> torch.dtype:
        return next(s for s in self.sites if s.kind == "mlp").module.weight.dtype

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
        mixer = anatomy.module(layer, parts.mixer)
        found = []
        if parts.deltanet:
            found += [Site(index, kind, mixer, 0, mixer.key_dim, n * mixer.key_dim) for n, kind in enumerate(QUERIES)]
        if parts.deltanet or rules.is_gated(mixer):
            out = anatomy.module(layer, parts.out)
            found.append(Site(index, "attn", out, 0, out.in_features))
        down = anatomy.module(layer, parts.down)
        found.append(Site(index, "mlp", down, 0, down.in_features))
        for site in found:
            sites.append(replace(site, start=start))
            start += site.width
    convolved()
    return Model(model_id, lm, tok, sites)


# Taps on query neurons by layer, read by the convolution of a Gated DeltaNet layer: each sees the convolution's output
# [batch, channels, position] after its activation and returns it, changed or not.
CONVOLVED: dict[int, list[Callable[[torch.Tensor], torch.Tensor]]] = {}


def convolved() -> None:
    """transformers' Gated DeltaNet convolution, once, made to pass its output through the taps of its layer: the only
    place query neurons exist apart, in prefill and in decoding alike."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    if getattr(qwen.causal_conv1d_forward, "tapped", False):
        return
    plain = qwen.causal_conv1d_forward

    def forward(conv1d, hidden_states, cache, layer_idx, *args, **kwargs):
        out = plain(conv1d, hidden_states, cache, layer_idx, *args, **kwargs)
        for fn in CONVOLVED.get(layer_idx, []):
            out = fn(out)
        return out

    forward.tapped = True  # ty: ignore[missing-attribute]
    qwen.causal_conv1d_forward = forward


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

    def channels(site: Site):
        def see(out: torch.Tensor) -> torch.Tensor:
            span = slice(site.offset, site.offset + site.width)
            new = fn(site, out[:, span].transpose(1, 2))
            if new is None:
                return out
            return torch.cat([out[:, : span.start], new.transpose(1, 2).to(out.dtype), out[:, span.stop :]], 1)

        return see

    handles = [site.module.register_forward_pre_hook(hook(site)) for site in sites if site.kind in WRITERS]
    added = [(site.layer, channels(site)) for site in sites if site.kind in QUERIES]
    for layer, see in added:
        CONVOLVED.setdefault(layer, []).append(see)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        for layer, see in added:
            CONVOLVED[layer].remove(see)


@dataclass(frozen=True, eq=False)
class Intervention:
    """An intervention on the model while it runs. steer [neurons] is added to the neurons; with rows, steer is [n,
    neurons] and row i of the batch gets steer[rows[i]]. vector (w) is added to the residual stream after a layer, a
    tensor of [hidden] or of [batch, 1, hidden]; null removes w's part from it there, where that part is positive:
    RePS's null projection. at names the positions those three act on: prompt, reply or both. system is a system
    prompt."""

    steer: torch.Tensor | None = None
    rows: Sequence[int] | None = None
    vector: tuple[int, torch.Tensor] | None = None
    null: tuple[int, torch.Tensor] | None = None
    system: str | None = None
    at: str = "both"


@contextmanager
def intervene(model: Model, intervention: Intervention | None, reply: torch.Tensor | None = None) -> Generator[None]:
    """intervention's steer and vector on every pass inside. reply [batch, position] flags the positions that hold
    a reply's tokens, in a pass over whole replies; without it the passes are a generation's: the first holds the
    prompts and each later one a single reply token."""
    intervention = intervention or Intervention()

    def placed(x: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        if intervention.at == "both":
            return new
        inside = reply if reply is not None else torch.full(x.shape[:2], x.shape[1] == 1, device=x.device)
        return torch.where((inside if intervention.at == "reply" else ~inside)[..., None], new, x)

    parts = {}
    if intervention.steer is not None:
        parts = {s.start: intervention.steer[..., s.span].to(model.device, model.dtype) for s in model.sites}
        if intervention.rows is not None:
            pick = torch.as_tensor(list(intervention.rows), device=model.device)
            parts = {start: steer[pick][:, None] for start, steer in parts.items()}

    def neurons(site: Site, x: torch.Tensor) -> torch.Tensor:
        return placed(x, x + parts[site.start])

    def stream(change: Callable[[torch.Tensor], torch.Tensor]):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            new = placed(hidden, change(hidden))
            return (new, *output[1:]) if isinstance(output, tuple) else new

        return hook

    def nulled(w: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        def change(x: torch.Tensor) -> torch.Tensor:
            d = w.to(x.device, torch.float32)
            along = (x.float() @ d).clamp_min(0) / (d @ d)
            return (x.float() - along[..., None] * d).to(x.dtype)

        return change

    layers, hooks = model.stack.layers, []
    if intervention.vector is not None:
        layer, vector = intervention.vector
        hooks.append(layers[layer].register_forward_hook(stream(lambda x: x + vector.to(x.device, x.dtype))))
    if intervention.null is not None:
        hooks.append(layers[intervention.null[0]].register_forward_hook(stream(nulled(intervention.null[1]))))
    try:
        with tap([s for s in model.sites if s.start in parts and bool(parts[s.start].any())], neurons):
            yield
    finally:
        for hook in hooks:
            hook.remove()


def like(model: Model, steer: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """steer rescaled site by site so that it writes to the residual as far as target does; at queries and keys, which
    write to no projection, so that it is as long as target there."""

    def size(s: Site, x: torch.Tensor) -> float:
        x = x[s.span].to(model.device, torch.float32)
        return float((s.module.weight.float() @ x).norm() if s.kind in WRITERS else x.norm())

    out = steer.clone().float()
    for s in model.sites:
        have, want = size(s, steer), size(s, target)
        out[s.span] *= want / have if have > 0 else 0.0
    return out


def norms(model: Model) -> np.ndarray:
    """[neurons] how far each neuron writes to the residual per unit of its activation: the norm of its column in its
    site's projection; 0 at queries and keys, which write to none."""
    return torch.cat([s.module.weight.float().norm(dim=0).cpu() if s.kind in WRITERS else torch.zeros(s.width)
                      for s in model.sites]).numpy()  # fmt: skip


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
             steers: Sequence[torch.Tensor | None] | None = None,
             temperature: float = 0.0) -> Iterator[tuple[list[int], list[list[int]]]]:  # fmt: skip
    """Yields, batch by batch, head indices and their replies' tokens, head i steered by steers[i] if given.
    Heads that share a steer should share the tensor, stacked once per batch."""
    stop = model.lm.generation_config.eos_token_id
    ends = set(stop if isinstance(stop, list) else [stop]) | {model.tok.pad_token_id}
    for chunk in batched(sorted(range(len(heads)), key=lambda i: -len(heads[i])), rows):
        taken = [steers[i] if steers is not None else None for i in chunk]
        distinct = list({id(p): p for p in taken if p is not None}.values())
        intervention = None
        if distinct:
            index = {id(p): n for n, p in enumerate(distinct)}
            table = torch.stack([*distinct, torch.zeros_like(distinct[0])])
            intervention = Intervention(steer=table, rows=[len(distinct) if p is None else index[id(p)] for p in taken])
        b = batch(model, [heads[i] for i in chunk])
        with intervene(model, intervention):
            out = model.lm.generate(input_ids=b.ids, attention_mask=b.mask, max_new_tokens=max_new_tokens,
                                    do_sample=temperature > 0, temperature=temperature or None, top_p=None,
                                    top_k=None, pad_token_id=model.tok.pad_token_id)  # fmt: skip
        got = out[:, b.ids.shape[1] :].tolist()
        yield list(chunk), [row[: next((i for i, t in enumerate(row) if t in ends), len(row))] for row in got]
