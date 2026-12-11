"""A loaded model as this project sees it: its units, a way to read or change them, chat prompts and replies.

A unit is one coordinate of the input of a projection that writes to the residual. An MLP neuron is coordinate n of
its down projection's input; an attention neuron is coordinate n of a gated mixer's output projection's input
(neuron_lens.attn_neurons: Qwen3.5's gated attention and Gated DeltaNet). Both are read and changed the same way, by
a forward pre-hook on that projection, so the whole model is one flat vector of units: layer by layer, the attention
neurons and then the MLP neurons, in the order the layer computes them.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import batched
from typing import Any

import torch
from neuron_lens import anatomy, arch, rules
from neuron_lens.transport import decoder_stack

KINDS = ("attn", "mlp")


@dataclass(frozen=True, eq=False)
class Site:
    """The units of one projection: a layer's attention neurons or its MLP neurons."""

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

    def write_norms(self) -> torch.Tensor:
        """The length of what each unit writes to the residual, its column of the projection."""
        return torch.cat([s.module.weight.float().norm(dim=0) for s in self.sites]).cpu()


def sites_of(lm) -> list[Site]:
    """Every site of a causal language model, in flat order.

    Routed experts are not handled yet. The plan for them: a unit of an expert is read as its router weight times
    its activation, zero on the tokens not routed to it. The residual then stays an exact sum of what units write,
    so a unit's share of a direction (along) and its gradient (sensitivity) mean what they mean on a dense model,
    and a mean difference mixes "routed more often" and "fires harder" the way the residual itself does."""
    out: list[Site] = []
    start = 0
    for index, layer in enumerate(decoder_stack(lm).layers):
        parts = anatomy.parts(layer)
        if parts.sparse:
            raise NotImplementedError("mixtures of experts need neuron_lens.experts, not wired in yet (see sites_of)")
        found = [("mlp", anatomy.module(layer, parts.down))]
        if parts.deltanet or rules.is_gated(anatomy.module(layer, parts.mixer)):
            found.insert(0, ("attn", anatomy.module(layer, parts.out)))
        for kind, module in found:
            out.append(Site(index, kind, module, start))
            start += module.in_features
    return out


def wrap(model_id: str, lm, tok) -> Model:
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return Model(model_id, lm, tok, sites_of(lm))


def decoding_states(half: bool = True) -> None:
    """How transformers' Gated DeltaNet layers keep their recurrent states between tokens while decoding: in the
    model's own dtype (bf16 for Qwen3.5-9B) when half, in float32 otherwise, and updated in place when Flash Linear
    Attention is installed. Called again, it switches.

    Decoding is bound by moving these states (inference_qwen35_9b), 48 MB a sequence in float32, read and written
    at every token. By default the kernel writes a new state, which transformers then copies into its cache, a
    second pass over it: Flash Linear Attention's kernel can write over the state it reads instead, so the copy is
    a copy onto itself, which torch skips (16% less per decoding batch, the same replies to the token). In bf16 the
    state is half as large: generation 1.3 to 1.5 times faster, at a drift of the next-token distributions no larger
    than the kernels' own rounding already gives (state_precision_qwen35_9b). The decoding kernel still computes in
    float32 and rounds the state it writes back. Only decoding keeps states: the forward passes of the means, the
    levels, the fluency and the gradient are left alone. transformers' rollback of states for assisted decoding would
    break under in-place updates, and this project does not use it."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    chunked = qwen.torch_chunk_gated_delta_rule
    chunked = getattr(chunked, "replaced", chunked)

    def rounded(*args, **kwargs):
        out, state = chunked(*args, **kwargs)
        return out, None if state is None else state.to(out.dtype)

    rounded.replaced = chunked  # ty: ignore[missing-attribute]
    qwen.torch_chunk_gated_delta_rule = rounded if half else chunked

    try:  # installed on Linux only (the gpu group of pyproject.toml)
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

    current = qwen.torch_recurrent_gated_delta_rule
    recurrent.replaced = getattr(current, "replaced", current)  # ty: ignore[missing-attribute]
    qwen.torch_recurrent_gated_delta_rule = recurrent


def load(model_id: str, device: str) -> Model:
    """The model in its half dtype (neuron_lens.arch.load_model) with its tokenizer, its recurrent states kept in
    that dtype and updated in place while decoding (decoding_states)."""
    from transformers import AutoTokenizer

    decoding_states()
    lm, _ = arch.load_model(model_id, device, eager=False)
    return wrap(model_id, lm, AutoTokenizer.from_pretrained(arch.chat_model(model_id)))


Tap = Callable[[Site, torch.Tensor], torch.Tensor | None]


@contextmanager
def tap(sites: Sequence[Site], fn: Tap) -> Generator[None]:
    """While open, fn sees each site's activations [batch, position, width] on every forward pass, and what it
    returns, if anything, replaces them. Taps opened earlier act first, so a tap opened inside another reads what
    the outer one wrote."""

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


def written(model: Model, push: torch.Tensor) -> list[torch.Tensor]:
    """[hidden] per site: what push [units] writes to the residual there."""
    return [s.module.weight @ push[s.span].to(model.device, s.module.weight.dtype) for s in model.sites]


def along(model: Model, direction: torch.Tensor) -> torch.Tensor:
    """[units]: how far each unit's write points along direction [hidden], per unit of activation."""
    direction = direction.to(model.device)
    return torch.cat([direction.to(s.module.weight.dtype) @ s.module.weight for s in model.sites]).float().cpu()


def like(model: Model, push: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """push [units] rescaled site by site so that it writes to the residual as far as target does at each site."""
    out = push.clone().float()
    for site, have, want in zip(model.sites, written(model, push), written(model, target), strict=True):
        have, want = float(have.float().norm()), float(want.float().norm())
        out[site.span] *= want / have if have > 0 else 0.0
    return out


def steer(model: Model, push: torch.Tensor, rows: Sequence[int] | None = None):
    """While open, adds a push to every unit at every position. push is [units], the same for every row of a batch,
    or [n, units] with rows naming the push each row of the batch takes, so that one batch can carry many pushes.
    A push of zero leaves a unit alone."""
    pick = None if rows is None else torch.as_tensor(list(rows), device=model.device)
    moved = {}
    for s in model.sites:
        part = push[..., s.span]
        if bool(part.any()):
            part = part.to(model.device, s.module.weight.dtype)
            moved[s.start] = part if pick is None else part[pick][:, None]
    sites = [s for s in model.sites if s.start in moved]
    return tap(sites, lambda site, x: x + moved[site.start].to(x.dtype))


def chat(model: Model, user: str, system: str | None = None, thinking: bool = False) -> str:
    """The prompt's text up to where the reply starts. With thinking off the reply starts at the answer; with it
    on, at the thoughts that come before."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": user})
    return model.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


@dataclass
class Batch:
    """Prompts with their replies, padded on the left. reply marks the reply's positions, last the prompt's last
    position, the one that predicts the reply's first token."""

    ids: torch.Tensor
    mask: torch.Tensor
    reply: torch.Tensor
    last: torch.Tensor


def batch(model: Model, prompts: Sequence[str], replies: Sequence[Sequence[int]] | None = None) -> Batch:
    heads = [model.tok(p, add_special_tokens=False).input_ids for p in prompts]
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


@torch.no_grad()
def forward(model: Model, b: Batch, keep: int = 0) -> torch.Tensor:
    """One pass over the batch, for the taps that are open. Returns the logits of the last keep positions, all of
    them for 0: a pass read only through its taps keeps 1, since the logits of a whole batch outgrow the model (100
    rows of 200 tokens are 11.5 GB on Qwen3.5's 248k-token vocabulary)."""
    return model.lm(input_ids=b.ids, attention_mask=b.mask, logits_to_keep=keep).logits


# Reply positions whose logits a pass of logprobs holds: in float32 on Qwen3.5's 248k-token vocabulary, 4,096 take
# 4 GB, and 192 replies of 96 tokens took 17 GB and ran out of memory on L40S.
LOGIT_TOKENS = 4096


def reply_logprobs(model: Model, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """[batch] each reply's summed log-probability and its number of tokens. Only the logits that predict a reply
    token are computed: the replies end every row, after the left padding."""
    width = int(b.reply.sum(1).max())
    if width == 0:
        zero = torch.zeros(len(b.ids), device=model.device)
        return zero, zero
    logits = model.lm(input_ids=b.ids, attention_mask=b.mask, logits_to_keep=width + 1).logits[:, :-1].float()
    target, keep = b.ids[:, -width:], b.reply[:, -width:]
    picked = logits.log_softmax(-1).gather(-1, target[..., None])[..., 0]
    return (picked * keep).sum(1), keep.sum(1).float()


def sensitivity(model: Model, b: Batch, unit: int | None = None, weights: torch.Tensor | None = None) -> torch.Tensor:
    """[units]: the gradient of the replies' summed log-probability, each row's weighted by weights if given, with
    respect to a push of every unit at every position. A unit's gradient times a push of it is, to first order, how
    much more likely the push makes the replies. Given a unit, the gradient is of that unit's activation summed over
    the replies' positions instead, read before any push of its own: the gradient times a push of an earlier unit is
    how far the push moves it."""
    pushes = [torch.zeros(s.width, device=model.device, requires_grad=True) for s in model.sites]
    index = {s.start: p for s, p in zip(model.sites, pushes, strict=True)}
    seen: list[torch.Tensor] = []

    def pushed(site: Site, x: torch.Tensor) -> torch.Tensor:
        if unit is not None and site.start <= unit < site.span.stop:
            seen.append((x[..., unit - site.start].float() * b.reply).sum())
        return (x.float() + index[site.start]).to(x.dtype)

    with torch.enable_grad(), tap(model.sites, pushed):
        if unit is None:
            each = reply_logprobs(model, b)[0]
            total = (each if weights is None else each * weights.to(each.device)).sum()
        else:
            model.lm(input_ids=b.ids, attention_mask=b.mask, logits_to_keep=1)
            total = seen[0]
        if total.requires_grad:  # a unit of the first site has nothing before it
            total.backward()
    return torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in pushes]).cpu()


@torch.no_grad()
def reply(model: Model, prompts: Sequence[str], max_new_tokens: int, temperature: float = 0.0) -> list[list[int]]:
    """Each prompt's reply, as token ids, without the token that ends it: greedy, or sampled at a temperature."""
    b = batch(model, prompts)
    out = model.lm.generate(
        input_ids=b.ids,
        attention_mask=b.mask,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature or None,
        top_p=None,
        top_k=None,
        pad_token_id=model.tok.pad_token_id,
    )
    stop = model.lm.generation_config.eos_token_id
    ends = set(stop if isinstance(stop, list) else [stop]) | {model.tok.pad_token_id}
    replies = []
    for row in out[:, b.ids.shape[1] :].tolist():
        cut = next((i for i, token in enumerate(row) if token in ends), len(row))
        replies.append(row[:cut])
    return replies


def longest_first(prompts: Sequence[str], replies: Sequence[Sequence[int]] | None = None) -> list[int]:
    """Prompt indices from the longest prompt and reply down: batches cut from this order hold little padding."""
    size = lambda i: len(prompts[i]) + (4 * len(replies[i]) if replies is not None else 0)  # noqa: E731
    return sorted(range(len(prompts)), key=lambda i: -size(i))


def replies(
    model: Model,
    prompts: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
    pushes: Sequence[torch.Tensor | None] | None = None,
    temperature: float = 0.0,
) -> list[list[int]]:
    """Each prompt's reply as reply gives it, prompt i pushed by pushes[i] when there is one. However many prompts
    and pushes there are, they run batch_size at a time, longest first, each row of a batch with its own push:
    prompts that share a push should share the tensor, which is then stacked once per batch."""
    out: list[list[int]] = [[] for _ in prompts]
    for chunk in batched(longest_first(prompts), batch_size):
        taken = [pushes[i] if pushes is not None else None for i in chunk]
        distinct = list({id(p): p for p in taken if p is not None}.values())
        index = {id(p): n for n, p in enumerate(distinct)}
        pushed = nullcontext()
        if distinct:
            table = torch.stack([*distinct, torch.zeros_like(distinct[0])])
            pushed = steer(model, table, [len(distinct) if p is None else index[id(p)] for p in taken])
        with pushed:
            got = reply(model, [prompts[i] for i in chunk], max_new_tokens, temperature)
        for i, ids in zip(chunk, got, strict=True):
            out[i] = ids
    return out


def packed(sizes: Sequence[int], rows: int, tokens: int) -> list[list[int]]:
    """Indices cut into passes, the largest size first: at most rows a pass, and at most tokens once every row of a
    pass is padded to its first, unless a single row holds more."""
    out: list[list[int]] = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        if out and len(out[-1]) < rows and (len(out[-1]) + 1) * sizes[out[-1][0]] <= tokens:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def logprobs(model: Model, prompts: Sequence[str], answers: Sequence[Sequence[int]], batch_size: int) -> torch.Tensor:
    """[prompts]: each reply's mean log-probability per token after its prompt, NaN for an empty reply; longest reply
    first, at most batch_size rows a pass and at most LOGIT_TOKENS reply positions unless a single reply holds more."""
    out = torch.full((len(prompts),), torch.nan)
    chunks = packed([len(a) for a in answers], batch_size, LOGIT_TOKENS)
    for chunk in chunks:
        with torch.no_grad():
            total, count = reply_logprobs(model, batch(model, [prompts[i] for i in chunk], [answers[i] for i in chunk]))
        out[list(chunk)] = torch.where(count > 0, total / count.clamp_min(1), torch.nan).cpu()
    return out


def text(model: Model, ids: Sequence[int]) -> str:
    return model.tok.decode(ids, skip_special_tokens=True)
