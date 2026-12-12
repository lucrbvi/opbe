"""A unit is one input coordinate of a projection that writes to the residual: an MLP neuron (down projection) or an
attention neuron (output projection of a gated mixer). The whole model is one flat vector of units, layer by layer."""

from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import batched
from typing import Any

import torch
from neuron_lens import anatomy, arch, rules
from neuron_lens.transport import decoder_stack

LOGIT_TOKENS = 4096  # reply positions whose float32 logits a pass holds: 4 GB on a 248k-token vocabulary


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

    fast_decoding()
    lm, _ = arch.load_model(model_id, device, eager=False)
    return wrap(model_id, lm, AutoTokenizer.from_pretrained(arch.chat_model(model_id)))


def fast_decoding() -> None:
    """Gated DeltaNet states kept in bf16 and updated in place while decoding: 1.5 times faster (gpu.toml)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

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
    """fn sees each site's input [batch, position, width] on every forward pass; what it returns replaces it."""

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


def steer(model: Model, push: torch.Tensor, rows: Sequence[int] | None = None):
    """Adds push [units] to every unit at every position; or, with rows, push [n, units] row by row of the batch."""
    pick = None if rows is None else torch.as_tensor(list(rows), device=model.device)
    moved = {}
    for s in model.sites:
        part = push[..., s.span]
        if bool(part.any()):
            part = part.to(model.device, s.module.weight.dtype)
            moved[s.start] = part if pick is None else part[pick][:, None]
    return tap([s for s in model.sites if s.start in moved], lambda site, x: x + moved[site.start].to(x.dtype))


def like(model: Model, push: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """push rescaled site by site so that it writes to the residual as far as target does."""
    out = push.clone().float()
    for s in model.sites:
        w = s.module.weight
        have = float((w @ push[s.span].to(model.device, w.dtype)).float().norm())
        want = float((w @ target[s.span].to(model.device, w.dtype)).float().norm())
        out[s.span] *= want / have if have > 0 else 0.0
    return out


def strength(model: Model, push: torch.Tensor) -> float:
    """How far a push moves the residual stream: the norm of what it writes there, over every site."""
    total = 0.0
    for s in model.sites:
        if bool(push[s.span].any()):
            w = s.module.weight
            total += float((w @ push[s.span].to(model.device, w.dtype)).float().norm()) ** 2
    return total**0.5


def chat(tok, user: str, system: str | None = None) -> str:
    said = [{"role": "system", "content": system}] if system else []
    return tok.apply_chat_template([*said, {"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)  # fmt: skip


def tokens(model: Model, head: str | Sequence[int]) -> list[int]:
    """A prompt's tokens: its text tokenized, or the tokens themselves when given, such as a prompt and the start of
    a reply."""
    return model.tok(head, add_special_tokens=False).input_ids if isinstance(head, str) else list(head)


def text(model: Model, ids: Sequence[int]) -> str:
    return model.tok.decode(ids, skip_special_tokens=True)


@dataclass
class Batch:
    """Prompts with their replies, padded on the left; last is the prompt's last position."""

    ids: torch.Tensor
    mask: torch.Tensor
    reply: torch.Tensor
    last: torch.Tensor


def batch(
    model: Model, prompts: Sequence[str | Sequence[int]], replies: Sequence[Sequence[int]] | None = None
) -> Batch:
    heads = [tokens(model, p) for p in prompts]
    tails = [list(r) for r in replies] if replies is not None else [[] for _ in prompts]
    width = max(len(h) + len(t) for h, t in zip(heads, tails, strict=True))
    ids = torch.full((len(heads), width), model.tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(heads), width), dtype=torch.long)
    reply = torch.zeros((len(heads), width), dtype=torch.bool)
    last = torch.zeros(len(heads), dtype=torch.long)
    for row, (head, tail) in enumerate(zip(heads, tails, strict=True)):
        pad = width - len(head) - len(tail)
        ids[row, pad:] = torch.tensor(head + tail)
        mask[row, pad:] = 1
        reply[row, width - len(tail) :] = bool(tail)
        last[row] = pad + len(head) - 1
    dev = model.device
    return Batch(ids.to(dev), mask.to(dev), reply.to(dev), last.to(dev))


def packed(sizes: Sequence[int], rows: int, tokens: int) -> list[list[int]]:
    """Indices cut into passes, largest first: at most rows a pass and at most tokens once padded to its first."""
    out: list[list[int]] = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        if out and len(out[-1]) < rows and (len(out[-1]) + 1) * sizes[out[-1][0]] <= tokens:
            out[-1].append(i)
        else:
            out.append([i])
    return out


@torch.no_grad()
def forward(model: Model, b: Batch) -> None:
    """A pass read only through taps: the logits of one position, since a whole batch's outgrow the card."""
    model.lm(input_ids=b.ids, attention_mask=b.mask, logits_to_keep=1)


def reply_logprobs(model: Model, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """[batch] each reply's summed log-probability and its number of tokens."""
    width = int(b.reply.sum(1).max())
    if width == 0:
        zero = torch.zeros(len(b.ids), device=model.device)
        return zero, zero
    logits = model.lm(input_ids=b.ids, attention_mask=b.mask, logits_to_keep=width + 1).logits[:, :-1].float()
    target, keep = b.ids[:, -width:], b.reply[:, -width:]
    picked = logits.log_softmax(-1).gather(-1, target[..., None])[..., 0]
    return (picked * keep).sum(1), keep.sum(1).float()


@torch.no_grad()
def fluency(model: Model, prompts: Sequence[str], replies: Sequence[Sequence[int]], batch_size: int) -> list[float]:
    """Each reply's mean log-probability per token under the model left alone, NaN when empty."""
    out = torch.full((len(prompts),), torch.nan)
    for part in packed([len(r) for r in replies], batch_size, LOGIT_TOKENS):
        total, count = reply_logprobs(model, batch(model, [prompts[i] for i in part], [replies[i] for i in part]))
        out[part] = torch.where(count > 0, total / count.clamp_min(1), torch.nan).cpu()
    return out.tolist()


@torch.no_grad()
def generate(model: Model, prompts: Sequence[str | Sequence[int]], max_new_tokens: int, batch_size: int,
             pushes: Sequence[torch.Tensor | None] | None = None,
             temperature: float = 0.0) -> Iterator[tuple[list[int], list[list[int]]]]:  # fmt: skip
    """Yields, batch by batch, prompt indices and their replies' tokens, prompt i pushed by pushes[i] if given.
    Longest prompts first; prompts that share a push should share the tensor, stacked once per batch."""
    stop = model.lm.generation_config.eos_token_id
    ends = set(stop if isinstance(stop, list) else [stop]) | {model.tok.pad_token_id}
    for chunk in batched(sorted(range(len(prompts)), key=lambda i: -len(prompts[i])), batch_size):
        taken = [pushes[i] if pushes is not None else None for i in chunk]
        distinct = list({id(p): p for p in taken if p is not None}.values())
        pushed = nullcontext()
        if distinct:
            index = {id(p): n for n, p in enumerate(distinct)}
            table = torch.stack([*distinct, torch.zeros_like(distinct[0])])
            pushed = steer(model, table, [len(distinct) if p is None else index[id(p)] for p in taken])
        b = batch(model, [prompts[i] for i in chunk])
        with pushed:
            out = model.lm.generate(input_ids=b.ids, attention_mask=b.mask, max_new_tokens=max_new_tokens,
                                    do_sample=temperature > 0, temperature=temperature or None, top_p=None,
                                    top_k=None, pad_token_id=model.tok.pad_token_id)  # fmt: skip
        rows = out[:, b.ids.shape[1] :].tolist()
        yield list(chunk), [row[: next((i for i, t in enumerate(row) if t in ends), len(row))] for row in rows]
