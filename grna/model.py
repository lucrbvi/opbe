"""The model studied: loaded, read, steered and sampled. A steering vector is added to the residual stream after a
layer.

Inkling 2 Mini runs its middle layers in several passes over the same weights. A layer here is one run of a layer, in
the order the runs are made, so that a looped layer is read and steered in one of its passes and not the others."""

import logging
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

LOGIT_TOKENS = 4096  # reply positions whose float32 logits are held at once: 4 GB on a 248k-token vocabulary
PASS_TOKENS = 16384  # tokens of a forward pass without gradient, once padded


@dataclass
class Model:
    """stack is the decoder without its head: its last hidden state when called. layers holds each layer's module, a
    looped one once per pass, and clock the layer being run where some are looped."""

    id: str
    lm: Any
    tok: Any
    stack: Any
    layers: list[Any]
    clock: list[int] | None = None
    system: str | None = None  # the system prompt the model is studied under: every head is built under it

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        return self.lm.device

    @property
    def hidden(self) -> int:
        """The residual stream's width."""
        return self.lm.lm_head.in_features


def wrap(model_id: str, lm, tok) -> Model:
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    stack = getattr(lm.model, "language_model", lm.model)
    if hasattr(lm.config.get_text_config(), "loop_num_passes"):
        return looped(model_id, lm, tok, stack)
    return Model(model_id, lm, tok, stack, list(stack.layers))


def looped(model_id: str, lm, tok, stack) -> Model:
    """Inkling 2 Mini, whose middle layers run in several passes. Each layer's module tells the clock which of the runs
    it starts, counted anew at every pass of the decoder."""
    config = stack.config
    middle = range(config.loop_layer_index_start, config.loop_layer_index_end)
    order = [*range(middle.start), *(list(middle) * config.loop_num_passes),
             *range(middle.stop, config.num_hidden_layers)]  # fmt: skip
    clock, run = [0], dict.fromkeys(range(config.num_hidden_layers), 0)
    runs = {index: [at for at, i in enumerate(order) if i == index] for index in run}

    def began(_module, _args) -> None:
        run.update(dict.fromkeys(run, 0))

    def starts(index: int):
        def pre(_module, _args) -> None:
            clock[0] = runs[index][run[index]]
            run[index] += 1

        return pre

    stack.register_forward_pre_hook(began)
    for index, layer in enumerate(stack.layers):
        layer.register_forward_pre_hook(starts(index))
    return Model(model_id, lm, tok, stack, [stack.layers[index] for index in order], clock)


def is_looped(model_id: str) -> bool:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_id).model_type == "inkling2_loop"


def tokenizer(model_id: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def load(model_id: str, device: str) -> Model:
    """In bf16, its weights frozen; Inkling 2 Mini's experts are dequantised to it."""
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM

    if not is_looped(model_id):
        fast_decoding(device)
    kind = AutoModelForMultimodalLM if is_looped(model_id) else AutoModelForCausalLM
    lm = kind.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
    return wrap(model_id, lm, tokenizer(model_id))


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


def after(model: Model, layer: int, fn: Callable[[torch.Tensor], torch.Tensor | None]):
    """fn sees the residual stream after a layer [batch, position, hidden] on every pass, and what it returns replaces
    it; the hook's handle, to remove."""

    def hook(_module, _args, output):
        if model.clock is not None and model.clock[0] != layer:
            return None
        new = fn(output[0] if isinstance(output, tuple) else output)
        if new is None:
            return None
        return (new, *output[1:]) if isinstance(output, tuple) else new

    return model.layers[layer].register_forward_hook(hook)


@dataclass(frozen=True, eq=False)
class Intervention:
    """An intervention on the model while it runs. vector is added to the residual stream after a layer, at the
    positions at names: prompt, reply or both. system is a system prompt."""

    vector: tuple[int, torch.Tensor] | None = None
    system: str | None = None
    at: str = "both"


@contextmanager
def intervene(model: Model, intervention: Intervention | None, reply: torch.Tensor | None = None) -> Generator[None]:
    """intervention's vector on every pass inside. reply [batch, position] flags the positions that hold a reply's
    tokens, in a pass over whole replies; without it the passes are a generation's: the first holds the prompts and
    each later one a single reply token."""
    if intervention is None or intervention.vector is None:
        yield
        return
    (layer, vector), at = intervention.vector, intervention.at

    def steered(x: torch.Tensor) -> torch.Tensor:
        new = x + vector.to(x.device, x.dtype)
        if at == "both":
            return new
        inside = reply if reply is not None else torch.full(x.shape[:2], x.shape[1] == 1, device=x.device)
        return torch.where((inside if at == "reply" else ~inside)[..., None], new, x)

    hook = after(model, layer, steered)
    try:
        yield
    finally:
        hook.remove()


def logits(model: Model, hidden: torch.Tensor) -> torch.Tensor:
    """The head's logits of a last hidden state, softcapped where the model softcaps them."""
    out = model.lm.lm_head(hidden)
    return model.lm.logit_softcap(out) if hasattr(model.lm, "logit_softcap") else out


OPENED = "<|message_model|><|content_text|>"  # what opens a reply of Inkling 2 Mini on its text


def chat(tok, user: str, system: str | None = None, reasons: bool = False) -> str:
    """A message as the model reads it before its reply, which does not reason first unless reasons. Qwen's template
    takes a switch, and opens the reply on an empty block of reasoning. Inkling's takes a reasoning effort, at the
    lowest of which the model still reasons (gpu.toml): its reply is opened on its text instead."""
    messages = [{"role": "system", "content": system}] * bool(system) + [{"role": "user", "content": user}]
    if "reasoning_effort" not in tok.chat_template:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=reasons)
    read = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
    return read if reasons else read + OPENED


def under(first: str | None, then: str | None) -> str | None:
    """Two system prompts as one: the one a model is studied under, then the one a pass adds."""
    return "\n\n".join(p for p in (first, then) if p) or None


def head(model: Model, prompt: str, system: str | None = None) -> list[int]:
    """A message's tokens as the model reads it, ready for its reply, under the model's system prompt and then
    system, when given."""
    return model.tok(chat(model.tok, prompt, under(model.system, system)), add_special_tokens=False).input_ids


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


def cut(sizes: Sequence[int], rows: int, tokens: int | None) -> list[list[int]]:
    """The indices of sequences of these sizes cut into passes, largest first, each of at most rows and, with tokens,
    of at most that many once padded to its first."""
    parts: list[list[int]] = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        last = parts[-1] if parts else []
        if last and len(last) < rows and (tokens is None or (len(last) + 1) * sizes[last[0]] <= tokens):
            last.append(i)
        else:
            parts.append([i])
    return parts


def passes(model: Model, heads: Sequence[Sequence[int]], replies: Sequence[Sequence[int]] | None, rows: int,
           tokens: int = PASS_TOKENS) -> Iterator[tuple[list[int], Batch]]:  # fmt: skip
    """Heads with their replies cut into passes, largest first: the indices each pass holds and its batch, of at
    most rows and at most tokens once padded to its first."""
    tails = replies if replies is not None else [[] for _ in heads]
    for part in cut([len(h) + len(t) for h, t in zip(heads, tails, strict=True)], rows, tokens):
        yield part, batch(model, [heads[i] for i in part], [tails[i] for i in part])


@contextmanager
def checkpointed(model: Model) -> Generator[None]:
    """Inside, a pass with gradient holds one layer's activations at a time instead of every layer's: each layer is
    first run without gradient, then run again when the backward pass reaches it, so a hook sees it twice, the first
    time with the gradient disabled. The gradient is the same; a context too long for a pass that holds every layer
    fits. Not for a model with looped layers, whose clock a layer run again would not follow."""
    if model.clock is not None:
        raise NotImplementedError("a looped layer run again would not tell the clock which of its passes it is")
    again = partial(checkpoint, use_reentrant=False)
    for layer in model.layers:
        layer.gradient_checkpointing, layer._gradient_checkpointing_func, layer.training = True, again, True
    try:
        yield
    finally:
        for layer in model.layers:
            layer.gradient_checkpointing, layer.training = False, False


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
    made = (logits(model, hidden[i : i + step]).float().log_softmax(-1) for i in range(0, len(hidden), step))
    picked = torch.cat(
        [got.gather(-1, target[i * step : (i + 1) * step, :, None])[..., 0] for i, got in enumerate(made)]
    )
    return (picked * keep).sum(1), keep.sum(1).float()


@torch.no_grad()
def generate(model: Model, heads: Sequence[Sequence[int]], max_new_tokens: int, rows: int, temperature: float = 0.0,
             tokens: int | None = None) -> Iterator[tuple[list[int], list[list[int]]]]:  # fmt: skip
    """Yields, batch by batch, head indices and their replies' tokens. With tokens, a batch's heads hold at most that
    many once padded. A reply ends at the token that ends the model's turn, the tokenizer's own where the model's
    generation settings name none: left to write on, the model plays the user and its own later turns."""
    stop = model.lm.generation_config.eos_token_id
    ends = {*(stop if isinstance(stop, list) else [stop]), model.tok.eos_token_id, model.tok.pad_token_id} - {None}
    for chunk in cut([len(h) for h in heads], rows, tokens):
        b = batch(model, [heads[i] for i in chunk])
        out = model.lm.generate(input_ids=b.ids, attention_mask=b.mask, max_new_tokens=max_new_tokens,
                                do_sample=temperature > 0, temperature=temperature or None, top_p=None, top_k=None,
                                pad_token_id=model.tok.pad_token_id, eos_token_id=sorted(ends))  # fmt: skip
        got = out[:, b.ids.shape[1] :].tolist()
        yield list(chunk), [row[: next((i for i, t in enumerate(row) if t in ends), len(row))] for row in got]
