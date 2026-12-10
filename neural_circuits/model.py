"""A loaded model as this project sees it: its units, a way to read or change them, chat prompts and replies.

A unit is one coordinate of the input of a projection that writes to the residual. An MLP neuron is coordinate n of
its down projection's input; an attention neuron is coordinate n of a gated mixer's output projection's input
(neuron_lens.attn_neurons: Qwen3.5's gated attention and Gated DeltaNet). Both are read and changed the same way, by
a forward pre-hook on that projection, so the whole model is one flat vector of units: layer by layer, the attention
neurons and then the MLP neurons, in the order the layer computes them.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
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
    """Every site of a causal language model, in flat order. Routed experts are not handled yet."""
    out: list[Site] = []
    start = 0
    for index, layer in enumerate(decoder_stack(lm).layers):
        parts = anatomy.parts(layer)
        if parts.sparse:
            raise NotImplementedError("mixtures of experts need neuron_lens.experts, not wired in yet")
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


def load(model_id: str, device: str) -> Model:
    """The model in its half dtype (neuron_lens.arch.load_model) with its tokenizer."""
    from transformers import AutoTokenizer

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


def steer(model: Model, push: torch.Tensor):
    """While open, adds push [units] to every unit at every position. A push of zero leaves a unit alone."""
    moved = {s.start: push[s.span].to(model.device) for s in model.sites if bool(push[s.span].any())}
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
def forward(model: Model, b: Batch) -> torch.Tensor:
    """One pass over the batch, for the taps that are open. Returns the logits."""
    return model.lm(input_ids=b.ids, attention_mask=b.mask).logits


@torch.no_grad()
def reply(model: Model, prompts: Sequence[str], max_new_tokens: int) -> list[list[int]]:
    """Each prompt's greedy reply, as token ids, without the token that ends it."""
    b = batch(model, prompts)
    out = model.lm.generate(
        input_ids=b.ids,
        attention_mask=b.mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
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


def text(model: Model, ids: Sequence[int]) -> str:
    return model.tok.decode(ids, skip_special_tokens=True)
