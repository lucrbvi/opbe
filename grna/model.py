"""A neuron is one coordinate the model computes that Neuron Lens reads as one: an input coordinate of a projection that
writes to the residual, an MLP neuron (down projection) or an attention neuron (output projection of a gated mixer); or
a query neuron of a Gated DeltaNet layer, one channel of its keys (kind key) or of its queries (kind query), read after
its convolution and SiLU, before the L2 norm; or, where a model's query and key projections are made of ReLU neurons
(Goodfire's Inkling 2 Mini QK Neurons), one of those, of the same two kinds. The whole model is one flat vector of
neurons, layer by layer, in the order a layer computes them: queries, keys, attention neurons, MLP neurons.

A sparse MLP's neurons are its experts' side by side, as Neuron Lens counts them, each expert a site: a neuron's
activation is the coefficient of its write, the routing weight times the gated activation where its expert is chosen
and 0 at every other position, and a steer reaches it only where its expert is chosen.

Inkling 2 Mini runs its middle layers in several passes over the same weights. A layer here is one run of a layer, in
the order the runs are made, so that a looped layer's neurons are counted, read and steered once per pass."""

import logging
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
import torch
from neuron_lens import anatomy, arch, rules
from neuron_lens.transport import decoder_stack
from torch.utils.checkpoint import checkpoint

LOGIT_TOKENS = 4096  # reply positions whose float32 logits are held at once: 4 GB on a 248k-token vocabulary
PASS_TOKENS = 16384  # tokens of a forward pass without gradient, once padded


WRITERS = ("attn", "mlp")  # the kinds whose neurons are the input of a projection that writes to the residual
QUERIES = ("query", "key")  # a Gated DeltaNet's query neurons, its convolution's output channels, or ReLU ones


class Written(torch.nn.Module):
    """The queries or keys of a layer's heads [..., heads x head width] written by their ReLU neurons, its input
    [..., heads x neurons a head]: each neuron times its direction [heads, neurons a head, head width]."""

    def __init__(self, directions: torch.Tensor):
        super().__init__()
        self.directions = torch.nn.Parameter(directions, requires_grad=False)
        self.width = directions.shape[0] * directions.shape[1]

    def forward(self, neurons: torch.Tensor) -> torch.Tensor:
        each = neurons.unflatten(-1, self.directions.shape[:2])
        return torch.einsum("...hn,hnd->...hd", each, self.directions).flatten(-2)


class Projection(torch.nn.Module):
    """A query or key projection made of ReLU neurons, in place of a linear one."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, directions: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.bias = torch.nn.Parameter(bias, requires_grad=False)
        self.written = Written(directions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.written(torch.nn.functional.linear(x, self.weight, self.bias).relu())


def projected(lm, tensors: dict[str, torch.Tensor]) -> None:
    """The linear query and key projections of Inkling 2 Mini's layers replaced by those made of ReLU neurons, from
    the tensors Goodfire names layers.{layer}.w, b and dec_ for q and k."""
    for index, layer in enumerate(getattr(lm.model, "language_model", lm.model).layers):
        for side, holder in (("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj)):
            old = holder.linear.weight
            weight, bias, directions = (
                tensors[f"layers.{index}.{name}{side}"].to(old.device, old.dtype) for name in ("w", "b", "dec_")
            )
            if (weight.shape[1], directions.shape[0] * directions.shape[2]) != (old.shape[1], old.shape[0]):
                raise ValueError(f"layer {index}: its {side} neurons do not fit the projection they replace")
            holder.linear = Projection(weight, bias, directions)


@dataclass(frozen=True, eq=False)
class Site:
    """A layer's neurons of one kind, or those of one expert of its sparse MLP. module is the projection whose input
    they are; for a Gated DeltaNet's queries and keys its mixer, whose convolution's output holds them from channel
    offset on; for an expert the sparse MLP. first is the site's first neuron as its layer numbers them, an expert's
    after those of the experts before it. clock, where a module runs in several passes, holds the layer being
    run."""

    layer: int
    kind: str
    module: Any
    start: int
    width: int
    offset: int = 0
    first: int = 0
    expert: int | None = None
    clock: list[int] | None = None

    @property
    def span(self) -> slice:
        return slice(self.start, self.start + self.width)

    @property
    def running(self) -> bool:
        """Whether the pass under way is this site's."""
        return self.clock is None or self.clock[0] == self.layer

    @property
    def convolved(self) -> bool:
        """Whether its neurons are a Gated DeltaNet convolution's output channels, and not a module's input."""
        return self.kind in QUERIES and not isinstance(self.module, Written)


@dataclass
class Model:
    """stack is the decoder without its head: its last hidden state when called. layers holds each layer's module, a
    looped one once per pass, and clock the layer being run where some are looped."""

    id: str
    lm: Any
    tok: Any
    sites: list[Site]
    stack: Any
    layers: list[Any]
    clock: list[int] | None = None
    system: str | None = None  # the system prompt the model is studied under: every head is built under it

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
        return self.lm.lm_head.in_features

    @property
    def dtype(self) -> torch.dtype:
        return self.lm.lm_head.weight.dtype


def numbered(found: list[Site]) -> list[Site]:
    """The sites one after the other in the flat vector of neurons."""
    sites, start = [], 0
    for site in found:
        sites.append(replace(site, start=start))
        start += site.width
    return sites


def wrap(model_id: str, lm, tok) -> Model:
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    if hasattr(lm.config.get_text_config(), "loop_num_passes"):
        return looped(model_id, lm, tok)
    found = []
    for index, layer in enumerate(decoder_stack(lm).layers):
        parts = anatomy.parts(layer)
        if parts.sparse:
            raise NotImplementedError("mixtures of experts are not handled")
        mixer = anatomy.module(layer, parts.mixer)
        if parts.deltanet:
            found += [Site(index, kind, mixer, 0, mixer.key_dim, n * mixer.key_dim) for n, kind in enumerate(QUERIES)]
        if parts.deltanet or rules.is_gated(mixer):
            out = anatomy.module(layer, parts.out)
            found.append(Site(index, "attn", out, 0, out.in_features))
        down = anatomy.module(layer, parts.down)
        found.append(Site(index, "mlp", down, 0, down.in_features))
    convolved()
    stack = decoder_stack(lm)
    return Model(model_id, lm, tok, numbered(found), stack, list(stack.layers))


def looped(model_id: str, lm, tok) -> Model:
    """Inkling 2 Mini: gated attention and a sparse MLP in every layer, the middle layers run in several passes, and
    query neurons where its query and key projections are made of ReLU neurons (projected). Each
    layer's module tells the clock which of the runs it starts, counted anew at every pass of the decoder."""
    stack = getattr(lm.model, "language_model", lm.model)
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
    found = []
    for at, index in enumerate(order):
        layer = stack.layers[index]
        out, experts = layer.self_attn.o_proj.linear, layer.mlp.experts
        for kind, made in zip(QUERIES, (layer.self_attn.q_proj.linear, layer.self_attn.k_proj.linear), strict=True):
            if isinstance(made, Projection):
                found.append(Site(at, kind, made.written, 0, made.written.width, clock=clock))
        found.append(Site(at, "attn", out, 0, out.in_features, clock=clock))
        found += [Site(at, "mlp", layer.mlp, 0, experts.intermediate_dim, first=e * experts.intermediate_dim, expert=e,
                       clock=clock) for e in range(experts.num_experts)]  # fmt: skip
        CLOCKS[id(layer.mlp)] = clock
    routed()
    return Model(model_id, lm, tok, numbered(found), stack, [stack.layers[index] for index in order], clock)


# Taps on the neurons of experts, by sparse MLP then by layer and expert: each sees the expert's neurons
# [batch, position, width], 0 where the expert is not chosen, and returns them, changed or not. CLOCKS holds each
# sparse MLP's clock.
ROUTED: dict[int, dict[tuple[int, int], list[Callable[[torch.Tensor], torch.Tensor]]]] = {}
CLOCKS: dict[int, list[int]] = {}


def routed() -> None:
    """transformers' sparse MLP of Inkling 2 Mini, once, made to pass the neurons of its tapped experts through their
    taps: an expert's write is then made from its neurons as the taps left them, and only at the positions it is chosen
    for. A sparse MLP with no tap runs transformers' own code."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

    block = inkling.Inkling2LoopSparseMoeBlock
    if getattr(block.forward, "tapped", False):
        return
    plain = block.forward

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        taps = ROUTED.get(id(self))
        if not taps:
            return plain(self, hidden_states)
        layer, experts = CLOCKS[id(self)][0], self.experts
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        _, weights, chosen = self.gate(flat)
        out = torch.zeros_like(flat, dtype=torch.float32)
        for expert in chosen.unique().tolist():
            if expert == experts.num_experts:
                continue
            rows, slot = torch.where(chosen == expert)
            neurons = experts._apply_gate(torch.nn.functional.linear(flat[rows], experts.gate_up_proj[expert]))
            weight = weights[rows, slot, None]
            if (layer, expert) in taps:
                seen = torch.zeros(len(flat), neurons.shape[-1], dtype=torch.float32, device=flat.device)
                seen = seen.index_put((rows,), neurons.float() * weight).view(*hidden_states.shape[:2], -1)
                here = torch.zeros(len(flat), 1, dtype=torch.bool, device=flat.device).index_fill(0, rows, True)
                here = here.view(*hidden_states.shape[:2], 1)
                for fn in taps[layer, expert]:
                    seen = fn(seen) * here
                kept = seen.reshape(len(flat), -1)[rows].to(neurons.dtype)
                wrote = torch.nn.functional.linear(kept, experts.down_proj[expert]).float()
            else:
                wrote = torch.nn.functional.linear(neurons, experts.down_proj[expert]) * weight
            out.index_add_(0, rows, wrote.to(out.dtype))
        return out.to(flat.dtype).reshape(hidden_states.shape)

    forward.tapped = True  # ty: ignore[missing-attribute]
    block.forward = forward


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


def is_looped(model_id: str) -> bool:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_id).model_type == "inkling2_loop"


def tokenizer(model_id: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id if is_looped(model_id) else arch.chat_model(model_id))


def load(model_id: str, device: str) -> Model:
    if is_looped(model_id):
        from transformers import AutoModelForMultimodalLM

        # as Neuron Lens loads a model: in its half dtype, its weights frozen. Its experts are dequantised to it
        lm = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        neurons = getattr(lm.config, "qk_neurons_config", None)
        if neurons:  # Goodfire's: Inkling 2 Mini's own weights, and beside them its query and key neurons
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            projected(lm, load_file(hf_hub_download(model_id, neurons["weights_file"])))
        return wrap(model_id, lm.to(device).eval().requires_grad_(False), tokenizer(model_id))
    fast_decoding(device)
    lm, _ = arch.load_model(model_id, device, eager=False)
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


Tap = Callable[[Site, torch.Tensor], torch.Tensor | None]


@contextmanager
def tap(sites: Sequence[Site], fn: Tap) -> Generator[None]:
    """fn sees each site's neurons [batch, position, width] on every pass, a looped layer's site in its own pass alone;
    what it returns replaces them."""

    def hook(shared: list[Site]):
        def pre(_module, args):
            site = next((s for s in shared if s.running), None)
            new = None if site is None else fn(site, args[0])
            return None if new is None else (new,)

        return pre

    def expert(site: Site):
        def see(x: torch.Tensor) -> torch.Tensor:
            new = fn(site, x)
            return x if new is None else new

        return see

    def channels(site: Site):
        def see(out: torch.Tensor) -> torch.Tensor:
            span = slice(site.offset, site.offset + site.width)
            new = fn(site, out[:, span].transpose(1, 2))
            if new is None:
                return out
            return torch.cat([out[:, : span.start], new.transpose(1, 2).to(out.dtype), out[:, span.stop :]], 1)

        return see

    writers: dict[int, list[Site]] = {}
    for site in sites:
        if not site.convolved and site.expert is None:
            writers.setdefault(id(site.module), []).append(site)
    handles = [shared[0].module.register_forward_pre_hook(hook(shared)) for shared in writers.values()]
    added = [(site.layer, channels(site)) for site in sites if site.convolved]
    for layer, see in added:
        CONVOLVED.setdefault(layer, []).append(see)
    experts = [(ROUTED.setdefault(id(s.module), {}).setdefault((s.layer, s.expert), []), expert(s))
               for s in sites if s.expert is not None]  # fmt: skip
    for taps, see in experts:
        taps.append(see)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        for layer, see in added:
            CONVOLVED[layer].remove(see)
        for taps, see in experts:
            taps.remove(see)
        for block in [block for block, taps in ROUTED.items() if not any(taps.values())]:
            del ROUTED[block]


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
    """An intervention on the model while it runs. steer [neurons] is added to the neurons; with rows, steer is [n,
    neurons] and row i of the batch gets steer[rows[i]]. vector (w) is added to the residual stream after a layer, a
    tensor of [hidden] or of [batch, 1, hidden]; null removes w's part from it there, where that part is positive:
    RePS's null projection. at names the positions those three act on: prompt, reply or both. system is a system
    prompt. then is another intervention made with this one, so that neurons can be steered one way on the prompt and
    another on the reply; its own system prompt is not read."""

    steer: torch.Tensor | None = None
    rows: Sequence[int] | None = None
    vector: tuple[int, torch.Tensor] | None = None
    null: tuple[int, torch.Tensor] | None = None
    system: str | None = None
    at: str = "both"
    then: "Intervention | None" = None


@contextmanager
def intervene(model: Model, intervention: Intervention | None, reply: torch.Tensor | None = None) -> Generator[None]:
    """intervention's steer and vector on every pass inside. reply [batch, position] flags the positions that hold
    a reply's tokens, in a pass over whole replies; without it the passes are a generation's: the first holds the
    prompts and each later one a single reply token."""
    intervention = intervention or Intervention()

    def acted(x: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        if intervention.at == "both":
            return new
        inside = reply if reply is not None else torch.full(x.shape[:2], x.shape[1] == 1, device=x.device)
        return torch.where((inside if intervention.at == "reply" else ~inside)[..., None], new, x)

    parts = {}
    if intervention.steer is not None:
        moved = (intervention.steer != 0).reshape(-1, model.n_neurons).any(0).cpu().numpy()
        live = [s for s in model.sites if moved[s.span].any()]
        steer = intervention.steer.to(model.device, model.dtype)
        parts = {s.start: steer[..., s.span] for s in live}
        if intervention.rows is not None:
            pick = torch.as_tensor(list(intervention.rows), device=model.device)
            parts = {start: part[pick][:, None] for start, part in parts.items()}

    def neurons(site: Site, x: torch.Tensor) -> torch.Tensor:
        return acted(x, (x + parts[site.start]).to(x.dtype))

    def stream(change: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda hidden: acted(hidden, change(hidden))

    def nulled(w: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        def change(x: torch.Tensor) -> torch.Tensor:
            d = w.to(x.device, torch.float32)
            along = (x.float() @ d).clamp_min(0) / (d @ d)
            return (x.float() - along[..., None] * d).to(x.dtype)

        return change

    hooks = []
    if intervention.vector is not None:
        layer, vector = intervention.vector
        hooks.append(after(model, layer, stream(lambda x: x + vector.to(x.device, x.dtype))))
    if intervention.null is not None:
        hooks.append(after(model, intervention.null[0], stream(nulled(intervention.null[1]))))
    try:
        also = intervene(model, intervention.then, reply) if intervention.then else nullcontext()
        with tap([s for s in model.sites if s.start in parts], neurons), also:
            yield
    finally:
        for hook in hooks:
            hook.remove()


def writes(site: Site) -> torch.Tensor | None:
    """[hidden, width] the projection through which a site's neurons write to the residual, an expert's its own; None
    for queries and keys, which write to none."""
    if site.expert is not None:
        return site.module.experts.down_proj[site.expert]
    return site.module.weight if site.kind in WRITERS else None


def like(model: Model, steer: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """steer rescaled site by site so that it writes to the residual as far as target does; at queries and keys, which
    write to no projection, so that it is as long as target there. A site neither steers is left alone."""

    def size(s: Site, x: torch.Tensor) -> float:
        x, weight = x[s.span].to(model.device, torch.float32), writes(s)
        return float(x.norm() if weight is None else (weight.float() @ x).norm())

    moved = ((steer != 0) | (target != 0)).numpy()
    out = steer.clone().float()
    for s in model.sites:
        if moved[s.span].any():
            have, want = size(s, steer), size(s, target)
            out[s.span] *= want / have if have > 0 else 0.0
    return out


def norms(model: Model) -> np.ndarray:
    """[neurons] how far each neuron writes to the residual per unit of its activation: the norm of its column in its
    site's projection; 0 at queries and keys, which write to none."""
    wrote = (writes(s) for s in model.sites)
    return torch.cat([torch.zeros(s.width) if w is None else w.float().norm(dim=0).cpu()
                      for s, w in zip(model.sites, wrote, strict=True)]).numpy()  # fmt: skip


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
    first run without gradient, then run again when the backward pass reaches it, so a tap sees it twice, the first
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
def fluency(model: Model, heads: Sequence[Sequence[int]], replies: Sequence[Sequence[int]], rows: int) -> list[float]:
    """Each reply's mean log-probability per token under the model left alone, NaN when empty."""
    out = torch.full((len(heads),), torch.nan)
    for part, b in passes(model, heads, replies, rows):
        total, count = reply_logprobs(model, b)
        out[part] = torch.where(count > 0, total / count.clamp_min(1), torch.nan).cpu()
    return out.tolist()


@torch.no_grad()
def generate(model: Model, heads: Sequence[Sequence[int]], max_new_tokens: int, rows: int,
             steers: Sequence[torch.Tensor | None] | None = None, temperature: float = 0.0,
             tokens: int | None = None) -> Iterator[tuple[list[int], list[list[int]]]]:  # fmt: skip
    """Yields, batch by batch, head indices and their replies' tokens, head i steered by steers[i] if given.
    Heads that share a steer should share the tensor, stacked once per batch. With tokens, a batch's heads hold at
    most that many once padded. A reply ends at the token that ends the model's turn, the tokenizer's own where the
    model's generation settings name none: left to write on, the model plays the user and its own later turns."""
    stop = model.lm.generation_config.eos_token_id
    ends = {*(stop if isinstance(stop, list) else [stop]), model.tok.eos_token_id, model.tok.pad_token_id} - {None}
    for chunk in cut([len(h) for h in heads], rows, tokens):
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
                                    top_k=None, pad_token_id=model.tok.pad_token_id,
                                    eos_token_id=sorted(ends))  # fmt: skip
        got = out[:, b.ids.shape[1] :].tolist()
        yield list(chunk), [row[: next((i for i, t in enumerate(row) if t in ends), len(row))] for row in got]
