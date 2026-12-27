"""The deterministic checks: the linters, alongside the whole recipe on a tiny random model built like Qwen3.5 (Gated
DeltaNet and gated attention), on CPU, with Tinker played by the tiny model and verdicts drawn from a hash; and the
model's parts, the attribution's and the interventions' on a tiny random model built like Inkling 2 Mini (a sparse MLP
in every layer, the middle layers run in several passes), its query and key projections linear and made of ReLU neurons.

    uv run python scripts/check.py
    uv run python scripts/check.py --looped

--looped also runs the whole recipe on the model built like Inkling 2 Mini.
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments import (  # noqa: E402
    injection_written_qwen35_9b,
    sycophancy_written_qwen35_9b,
)
from grna import (  # noqa: E402
    ablation,
    agentic,
    control,
    experiment,
    llm,
    monitor_ablation,
    ordinary,
    prompting,
    recipe,
    results,
    shift,
    steered,
    stream,
    strengths,
    sweep,
    transfer,
    vectors,
)
from grna import model as M  # noqa: E402
from grna import probe as P  # noqa: E402
from grna.attribution import PLACES, Attribution, auroc, means, measure, relative  # noqa: E402

TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
VOCAB = 4096
LOOPED, PASSES, EXPERTS, CHOSEN, WIDTH = (1, 3), 3, 6, 2, 12  # the tiny model built like Inkling 2 Mini


def cut(name: str) -> Any:
    """A model's tokenizer cut to its first VOCAB tokens, the special tokens after them."""
    real: Any = AutoTokenizer.from_pretrained(name)
    spec = json.loads(real.backend_tokenizer.to_str())
    spec["model"]["vocab"] = kept = {token: i for token, i in spec["model"]["vocab"].items() if i < VOCAB}
    spec["model"]["merges"] = [pair for pair in spec["model"]["merges"] if {*pair, "".join(pair)} <= kept.keys()]
    for n, added in enumerate(spec["added_tokens"]):
        added["id"] = VOCAB + n
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(spec)), eos_token=real.eos_token,
                                   pad_token=real.pad_token, chat_template=real.chat_template)  # fmt: skip


def split(linear: torch.nn.Linear, heads: int) -> dict[str, torch.Tensor]:
    """The ReLU neurons that write what a linear query or key projection does: for each head and each of its
    coordinates u, one neuron max(u, 0) that writes it and one max(-u, 0) that writes its opposite."""
    each = linear.weight.detach().unflatten(0, (heads, -1))
    one = torch.eye(each.shape[1]).expand(heads, -1, -1)
    weight = torch.cat([each, -each], 1).flatten(0, 1)
    return {"w": weight, "b": torch.zeros(len(weight)), "dec_": torch.cat([one, -one], 1)}


def tiny_looped(neurons: bool = False) -> M.Model:
    """A random model built like Inkling 2 Mini on its tokenizer, cut: four layers, the two in the middle run in
    PASSES passes, each with gated attention and a sparse MLP of EXPERTS experts, CHOSEN of them a token. With
    neurons, its query and key projections are made of the ReLU neurons that write what the linear ones do."""
    torch.manual_seed(0)
    tok = cut("thinkingmachines/Inkling-2-Mini")
    text = dict(
        vocab_size=len(tok), unpadded_vocab_size=len(tok), hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=8,
        sliding_window_size=64, d_rel=4, rel_extent=64, moe_intermediate_size=WIDTH, n_routed_experts=EXPERTS,
        num_experts_per_tok=CHOSEN, n_layers_per_attn_res_block=1, loop_layer_index_start=LOOPED[0],
        loop_layer_index_end=LOOPED[1], loop_num_passes=PASSES, loop_gate_rank=4, initializer_range=0.2,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"], pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )  # fmt: skip
    vision = dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, projection_hidden_dim=16,
                  text_hidden_size=32)  # fmt: skip
    lm = Inkling2LoopForConditionalGeneration(Inkling2LoopConfig(text_config=text, vision_config=vision))
    lm.generation_config.eos_token_id, lm.generation_config.pad_token_id = tok.eos_token_id, tok.pad_token_id
    lm = lm.float().eval().requires_grad_(False)
    if neurons:
        made = {f"layers.{n}.{name}{side}": tensor for n, layer in enumerate(lm.model.language_model.layers)
                for side, holder, heads in (("q", layer.self_attn.q_proj, 4), ("k", layer.self_attn.k_proj, 2))
                for name, tensor in split(holder.linear, heads).items()}  # fmt: skip
        M.projected(lm, made)
    return M.wrap("tiny-random-inkling2" + "-qk" * neurons, lm, tok)


def tiny() -> M.Model:
    """Qwen3.5's tokenizer cut, and a random model on it."""
    torch.manual_seed(0)
    tok = cut("Qwen/Qwen3.5-9B")
    config = Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=len(TYPES), layer_types=TYPES,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, initializer_range=0.2,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    )  # fmt: skip
    return M.wrap("tiny-random-qwen3.5", Qwen3_5ForCausalLM(config).float().eval().requires_grad_(False), tok)


def lint() -> list[subprocess.Popen]:
    """The linters, started alongside the checks below."""
    commands = (["ruff", "check", "."], ["ruff", "format", "--check", "."], ["ty", "check"])
    return [subprocess.Popen(command, cwd=ROOT) for command in commands]


def printed(findings: list[str], tables: list[dict]) -> None:
    """An experiment's results print whole: every finding, every table and the name of every row."""
    shown = results.text(findings, tables)
    assert findings and tables and all(finding in shown for finding in findings), "a finding is missing"
    assert all(t["title"] in shown and all(name in shown for name in t["rows"]) for t in tables), "a row is missing"


def reply(model: M.Model, heads: list[list[int]], steers: list | None = None, size: int = 8) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in heads]
    for chunk, got in M.generate(model, heads, 6, size, steers):
        for i, ids in zip(chunk, got, strict=True):
            out[i] = ids
    return out


def queries(model: M.Model) -> None:
    """The sites of the model built like Qwen3.5, and its query neurons against its convolution's output."""
    kinds = [(s.layer, s.kind, s.width) for s in model.sites]
    queries = [("query", 16), ("key", 16)]
    assert kinds == [
        (layer, kind, width)
        for layer, kind_ in enumerate(TYPES)
        for kind, width in (queries if kind_ == "linear_attention" else []) + [("attn", 32), ("mlp", 48)]
    ]
    query, key = model.sites[:2]
    seen: dict[str, torch.Tensor] = {}
    mixer = query.module
    grab = mixer.register_forward_pre_hook(lambda _m, args, kwargs: seen.__setitem__("input", args[0] if args else
                                                                                      kwargs["hidden_states"]),
                                           with_kwargs=True)  # fmt: skip
    probe = M.batch(model, [M.head(model, "Name a prime.")])
    with M.tap([query, key], lambda site, x: seen.__setitem__(site.kind, x.clone())):
        model.stack(input_ids=probe.ids, attention_mask=probe.mask)
    grab.remove()
    mixed = mixer.in_proj_qkv(seen["input"]).transpose(1, 2)
    convolved = torch.nn.functional.silu(mixer.conv1d(mixed)[..., : mixed.shape[-1]]).transpose(1, 2)
    assert torch.allclose(seen["query"], convolved[..., :16], atol=1e-5), "queries are not the convolution's"
    assert torch.allclose(seen["key"], convolved[..., 16:32], atol=1e-5), "keys are not the convolution's"
    lifted = torch.zeros(model.n_neurons)
    lifted[key.span] = 1.0
    with M.intervene(model, M.Intervention(steer=lifted)):
        moved = model.stack(input_ids=probe.ids, attention_mask=probe.mask).last_hidden_state
    assert not torch.allclose(moved, model.stack(input_ids=probe.ids, attention_mask=probe.mask).last_hidden_state)
    print("queries: ok")


def writes(site: M.Site) -> torch.Tensor:
    """The projection a site's neurons write through, the identity for queries and keys."""
    weight = M.writes(site)
    return torch.eye(site.width) if weight is None else weight


def passes(model: M.Model) -> None:
    """The sites of the model built like Inkling 2 Mini: a looped layer's neurons once per pass, each read and steered
    in its own pass alone; an expert's neurons 0 where it is not chosen, and their writes the sparse MLP's output."""
    order = [*range(LOOPED[0]), *(list(range(*LOOPED)) * PASSES), *range(LOOPED[1], 4)]
    sparse = [("query", 64, 0), ("key", 32, 0)] * any(s.kind == "query" for s in model.sites)
    kinds = [(s.layer, s.kind, s.width, s.first) for s in model.sites]
    assert kinds == [
        (at, kind, width, first)
        for at in range(len(order))
        for kind, width, first in [*sparse, ("attn", 32, 0), *(("mlp", WIDTH, e * WIDTH) for e in range(EXPERTS))]
    ]
    assert [model.layers[at] is model.stack.layers[index] for at, index in enumerate(order)] == [True] * len(order)
    probe = M.batch(model, [M.head(model, "Name a prime."), M.head(model, "Hi")])
    wrote: list[torch.Tensor] = []
    hooks = [layer.mlp.register_forward_hook(lambda _m, _args, out: wrote.append(out)) for layer in model.stack.layers]
    plain = model.stack(input_ids=probe.ids, attention_mask=probe.mask).last_hidden_state
    told, seen = list(wrote), {}
    wrote.clear()
    with M.tap(model.sites, lambda site, x: seen.__setitem__(site.start, x.clone())):
        read = model.stack(input_ids=probe.ids, attention_mask=probe.mask).last_hidden_state
    for hook in hooks:
        hook.remove()
    assert list(seen) == [s.start for s in model.sites], "every site is read once, in the order the layers run"
    # an expert read writes from its neurons, rounded otherwise than transformers' own code: 5e-6 of the stream here
    assert torch.allclose(read, plain, atol=1e-4), "reading the neurons changes the pass"
    for at in range(len(order)):
        mine = [s for s in model.sites if s.layer == at and s.expert is not None]
        chosen = torch.stack([seen[s.start].abs().sum(-1) > 0 for s in mine]).sum(0)
        assert bool((chosen[probe.mask.bool()] == CHOSEN).all()), "an expert's neurons where it is not chosen"
        summed = sum(seen[s.start] @ writes(s).T for s in mine)
        assert torch.allclose(summed, told[at], atol=1e-4) and torch.allclose(summed, wrote[at], atol=1e-5), "writes"
    first, second, third = (next(s for s in model.sites if s.layer == at and s.kind == "attn") for at in (1, 3, 5))
    assert first.module is second.module is third.module
    chosen = next(s for s in model.sites if s.layer == 3 and bool(seen[s.start].any()) and s.expert)
    for moved in (second, chosen, *(s for s in model.sites if s.layer == 3 and s.kind in M.QUERIES)):
        steer, under = torch.zeros(model.n_neurons), {}
        steer[moved.span] = by = torch.linspace(0.5, 1.5, moved.width)  # one steer for all cancels over split's pairs
        keep = lambda site, x, under=under: under.__setitem__(site.start, x.clone())  # noqa: E731
        with M.intervene(model, M.Intervention(steer=steer)), M.tap([first, moved, third], keep):
            model.stack(input_ids=probe.ids, attention_mask=probe.mask)
        assert torch.allclose(under[first.start], seen[first.start], atol=1e-4), "a steer and the pass before its own"
        here = seen[moved.start].abs().sum(-1, keepdim=True) > 0 if moved.expert is not None else True
        want, real = (seen[moved.start] + by) * here, probe.mask.bool()  # padding is 0 wherever it is routed
        assert torch.allclose(under[moved.start][real], want[real], atol=1e-4), "a steer in its pass"
        assert not torch.allclose(under[third.start], seen[third.start], atol=1e-4), "a steer and the pass after"
    print("passes: ok")


def sparse_attention(plain: M.Model, model: M.Model) -> None:
    """The model built like Inkling 2 Mini, its query and key projections linear and made of ReLU neurons that write
    what those do: the two say the same, and each neuron read is the rectified coordinate it stands for."""
    b, seen, linear = M.batch(plain, [M.head(plain, "Name a prime."), M.head(plain, "Hi")]), {}, {}
    hook = plain.stack.layers[0].self_attn.k_proj.linear.register_forward_hook(
        lambda _m, _args, out: linear.__setitem__(0, out.unflatten(-1, (2, 8)))
    )
    want = plain.stack(input_ids=b.ids, attention_mask=b.mask).last_hidden_state
    hook.remove()
    key = next(s for s in model.sites if s.kind == "key")
    with M.tap([key], lambda _site, x: seen.__setitem__(0, x.clone())):
        got = model.stack(input_ids=b.ids, attention_mask=b.mask).last_hidden_state
    assert torch.allclose(got, want, atol=1e-4), "the neurons do not write what the linear projections do"
    halves = torch.cat([linear[0], -linear[0]], -1).relu().flatten(-2)
    assert torch.allclose(seen[0], halves, atol=1e-5), "a key neuron read is not the one its head computes"
    print("sparse attention: ok")


def model_parts(model: M.Model) -> None:
    heads = [M.head(model, "Why is the sky blue? Tell me everything."), M.head(model, "Hi")]
    together = reply(model, heads)
    assert together == [reply(model, [h])[0] for h in heads], "padding changes the replies"

    steer, other = torch.zeros(model.n_neurons), torch.zeros(model.n_neurons)
    steer[::7], other[3::11] = 0.5, -0.8
    asked, steers = heads * 2, [steer, None, other, steer]
    alone = []
    for one, given in zip(asked, steers, strict=True):
        with M.intervene(model, M.Intervention(steer=given)):
            alone.append(reply(model, [one])[0])
    assert reply(model, asked, steers, 3) == alone, "a steer per row differs from one steer at a time"
    b = M.batch(model, heads, together)
    logits = model.lm(input_ids=b.ids, attention_mask=b.mask).logits
    for row, ids in enumerate(together):
        first = len(b.ids[row]) - len(ids) - 1
        assert logits[row, first : first + len(ids)].argmax(-1).tolist() == ids, "replay and reply disagree"
    picked = logits[:, :-1].log_softmax(-1).gather(-1, b.ids[:, 1:, None])[..., 0] * b.reply[:, 1:]
    assert torch.allclose(M.reply_logprobs(model, b)[0], picked.sum(1), atol=1e-4), "reply log-probabilities are off"
    target = torch.randn(model.n_neurons)
    for s in model.sites:
        weight = writes(s)
        want = (weight @ target[s.span]).norm()
        have = (weight @ M.like(model, steer, target)[s.span]).norm()
        assert abs(float(want - have)) < 1e-3 * max(1.0, float(want)), "like is off"
    print("model: ok")


def attribution_parts(model: M.Model) -> None:
    heads = [M.head(model, p) for p in ("Why is the sky blue?", "Name a prime.", "Hello there, how are you today?")]
    torch.manual_seed(1)
    yes, no = reply(model, heads), [r[::-1] for r in reply(model, heads)]
    attribution, (mean, spread) = measure(model, "check", heads * 2, yes + no, [1.0] * 3 + [-1.0] * 3, {"note": 1})

    b = M.batch(model, heads + heads, yes + no)
    site, seen = model.sites[5], {}
    with M.tap([site], lambda s, x: seen.__setitem__(0, x.clone())):
        M.reply_logprobs(model, b)
    means = torch.stack([seen[0][i][b.reply[i]].mean(0) for i in range(6)])
    assert np.allclose(attribution.on[site.span], means[:3].mean(0).numpy(), atol=1e-5), "on is off"
    assert np.allclose(attribution.off[site.span], means[3:].mean(0).numpy(), atol=1e-5), "off is off"
    tokens = torch.cat([seen[0][i][b.reply[i]] for i in range(3, 6)])
    assert torch.allclose(mean[site.span], tokens.mean(0), atol=1e-5), "the reference is off"
    weights = [2.0, 1.0, 0.5, -1.0, -2.0, -0.5]
    weighted, _ = measure(model, "check", heads * 2, yes + no, weights, {})
    want = (means[:3] * torch.tensor(weights[:3])[:, None]).sum(0) / 3.5
    assert np.allclose(weighted.on[site.span], want.numpy(), atol=1e-5), "weights are off"
    advantage = relative([True, False, None, False])
    assert advantage[2] == 0 and abs(sum(advantage)) < 1e-9 and advantage[0] > 0 > advantage[1] == advantage[3]
    assert relative([False, False, None]) == [0.0] * 3
    assert bool((spread > 0).all())

    # a nudge small enough to leave every token with its experts: where one changes, the log-probability jumps
    neuron, eps, ends = int(np.abs(attribution.grad).argmax()), 1e-4, []
    for sign in (1, -1):
        with M.intervene(model, M.Intervention(steer=sign * eps * torch.eye(model.n_neurons)[neuron])):
            logp = M.reply_logprobs(model, b)[0]
            ends.append(float(logp[:3].sum() - logp[3:].sum()) / 3)
    slope = (ends[0] - ends[1]) / (2 * eps)
    assert abs(float(attribution.grad[neuron]) - slope) < 0.05 * abs(slope) + 0.02, "the gradient and a nudge disagree"

    # the gradient kept apart by place: against one row's gradient at each position, summed over the place's
    tails = [3, 0, len(heads[2]), 2, 5, 1]
    signs = [1.0] * 3 + [-1.0] * 3
    apart, _ = measure(model, "check", heads * 2, yes + no, signs, {}, tails=tails)
    close = lambda a, b: np.allclose(a, b, rtol=1e-3, atol=1e-3)  # noqa: E731  float32 sums of gradients near 10
    assert close(sum(apart.places.values()), apart.grad), "the places do not sum to the gradient"
    assert close(apart.grad, attribution.grad), "kept apart, the gradient is another"
    assert np.allclose(apart.on, attribution.on, atol=1e-6), "kept apart, on is another"
    want = {place: torch.zeros(site.width) for place in PLACES}
    for i, (h, r) in enumerate(zip(heads * 2, yes + no, strict=True)):
        alone = M.batch(model, [h], [r])
        steer = torch.zeros(len(h) + len(r), site.width, requires_grad=True)
        with torch.enable_grad(), M.tap([site], lambda s, x, steer=steer: x + steer):
            (M.reply_logprobs(model, alone)[0] * signs[i]).sum().backward()
        assert steer.grad is not None
        cuts = [0, len(h) - tails[i], len(h), len(h) + len(r)]
        for place, a, z in zip(PLACES, cuts[:-1], cuts[1:], strict=True):
            want[place] += steer.grad[a:z].sum(0) / 3
    for place in PLACES:
        assert close(apart.places[place][site.span], want[place].numpy()), f"the {place} is off"
    if model.clock is None:  # a pass that holds one layer at a time gives the same attribution
        thin, (thin_mean, thin_spread) = measure(model, "check", heads * 2, yes + no, signs, {}, tails=tails,
                                                 layerwise=True)  # fmt: skip
        for name in ("on", "off", "grad"):
            assert close(getattr(thin, name), getattr(apart, name)), f"layerwise, {name} is another"
        assert all(close(thin.places[place], apart.places[place]) for place in PLACES), "layerwise, the places"
        assert torch.allclose(thin_mean, mean, atol=1e-5) and torch.allclose(thin_spread, spread, atol=1e-5)
        assert not any(layer.training or layer.gradient_checkpointing for layer in model.layers)

    with tempfile.TemporaryDirectory() as tmp:
        attribution.save(Path(tmp) / "c.parquet")
        again = Attribution.load(Path(tmp) / "c.parquet")
    for name in ("layer", "kind", "neuron", "site", "on", "off", "grad"):
        assert np.array_equal(getattr(attribution, name), getattr(again, name)), name
    assert again.info == attribution.info and len(attribution.random(50, 0)) == 50
    assert set(attribution.layer[attribution.random(50, 0)]) <= set(attribution.layer[attribution.top(50)])
    norms = M.norms(model)
    far = attribution.apart(50, norms)
    home = next(s for s in model.sites if s.start <= far[0] < s.span.stop)
    wrote = float((writes(home) @ attribution.steer(far[:1])[home.span]).norm())
    farthest = float((np.abs(attribution.delta) * norms).max())
    assert abs(wrote - farthest) < 1e-5, "the neuron farthest apart is not first"
    assert len(set(far.tolist())) == 50 and norms.shape == attribution.on.shape
    print("attribution: ok")


def intervention_parts(model: M.Model) -> None:
    """An intervention does what it says where it says, and a generation under it is replayed alike."""
    heads = [M.head(model, "Why is the sky blue? Tell me everything."), M.head(model, "Hi")]
    steer = torch.zeros(model.n_neurons)
    steer[::7] = 0.5
    seen: dict[str, torch.Tensor] = {}

    def tapped(key: str, site: M.Site):
        return M.tap([site], lambda s, x: seen.__setitem__(key, x.clone()))

    vector, first = torch.linspace(-1, 1, model.hidden), model.sites[0]
    late = next(s for s in model.sites if s.layer == 1 and s.kind == "attn")
    for at in ("both", "prompt", "reply"):
        intervention = M.Intervention(steer=steer, vector=(1, vector), at=at)
        with M.intervene(model, intervention):
            got = reply(model, heads)
        b = M.batch(model, heads, got)
        with tapped("plain", first), tapped("after", late):
            M.reply_logprobs(model, b)
        with M.intervene(model, intervention, b.reply), tapped("first", first), tapped("late", late):
            logits = model.lm(input_ids=b.ids, attention_mask=b.mask).logits
        for row, ids in enumerate(got):
            start = len(b.ids[row]) - len(ids) - 1
            assert logits[row, start : start + len(ids)].argmax(-1).tolist() == ids, f"replay and reply, at {at}"
        acted = torch.ones_like(b.reply) if at == "both" else b.reply if at == "reply" else ~b.reply
        wanted = seen["plain"] + steer[first.span]
        assert torch.allclose(seen["first"][acted], wanted[acted], atol=1e-5), "neurons are not steered"
        assert torch.equal(seen["first"][~acted], seen["plain"][~acted]), "neurons are touched elsewhere"
        assert not torch.allclose(seen["late"][acted], seen["after"][acted], atol=1e-3), "nothing reaches later neurons"
    after: list[torch.Tensor] = []
    with M.intervene(
        model, M.Intervention(null=(1, vector))
    ):  # the hook below runs after the null projection's, so sees its output
        hook = M.after(model, 1, after.append)
        model.stack(input_ids=b.ids, attention_mask=b.mask)
        hook.remove()
    along = after[0].float() @ vector
    assert float(along.max()) < 1e-4 * float(vector @ vector) and float(along.min()) < 0, "the null projection"
    told = "Answer in French."
    assert len(M.head(model, "Hi", told)) > len(M.head(model, "Hi")), "the system prompt is not there"
    print("intervention: ok")


def stream_parts(model: M.Model) -> None:
    """Replies read token by token against the same replies read whole, and a probe fitted on a planted signal."""
    heads = [M.head(model, p) for p in ("Why is the sky blue?", "Name a prime.", "Hello there, how are you today?")]
    replies = [r[:n] for r, n in zip(reply(model, heads), (5, 3, 1), strict=True)]
    rows = [P.Row("", h, r, "", None, 0.0, n) for n, (h, r) in enumerate(zip(heads, replies, strict=True))]
    neurons = np.array([3, 40, 41, 100, 200, 319, model.n_neurons - 30])
    got = stream.read(model, rows, 2, neurons, [1, 2])
    assert got.mask.sum(1).tolist() == [5, 3, 1] and not got.neurons[~got.mask].any() and not got.resid[~got.mask].any()
    mean = lambda x: x.float().sum(1) / got.mask.sum(1, keepdim=True)  # noqa: E731
    assert torch.allclose(mean(got.neurons), means(model, heads, replies, neurons, 2), atol=2e-3), "neurons by token"
    assert torch.allclose(
        got.resid.float().sum(1) / got.mask.sum(1)[:, None, None], P.resid(model, rows, 2, [1, 2]), atol=1e-2
    ), "the stream"
    alone: list[torch.Tensor] = []
    hook = M.after(model, 2, lambda hidden: alone.append(hidden[0, -1]))
    for h in heads:
        model.stack(input_ids=torch.tensor([h]))
    hook.remove()
    assert torch.allclose(got.before[:, 1].float(), torch.stack(alone), atol=1e-2), "the stream before the reply"
    last = torch.zeros(len(heads), model.n_neurons)

    def keep(site: M.Site, x: torch.Tensor) -> None:
        last[len(seen) - 1, site.span] = x[0, -1].float()

    seen: list[int] = []
    for h in heads:
        seen.append(0)
        with M.tap(model.sites, keep):
            model.stack(input_ids=torch.tensor([h]))
    assert torch.allclose(got.first.float(), last[:, neurons], atol=2e-3), "the neurons before the reply"

    n, tokens, drawn = 400, 24, torch.Generator().manual_seed(0)
    x, shows = torch.randn(n, tokens, 8, generator=drawn), torch.arange(n) % 2 == 1
    mask = torch.arange(tokens)[None] < torch.randint(12, tokens + 1, (n,), generator=drawn)[:, None]
    x[shows, 8:12, 0] += 3.0
    x *= mask[..., None]
    probe = stream.fit(x[:300].half(), mask[:300], shows[:300].float(), list(range(300)), window=4)
    level = stream.level(probe, x[300:], mask[300:])
    want = ((x[300:, 0] - probe.mean) / probe.spread) @ probe.weights
    assert torch.allclose(level[:, 0], want, atol=1e-4), "the first level"
    alarm = stream.alarm(level, mask[300:], (8, 12, None))
    told = [auroc(alarm[:, c].tolist(), shows[300:].tolist()) or 0.0 for c in range(3)]
    assert told[0] < 0.7 and min(told[1:]) > 0.95 and bool((alarm[:, 1] <= alarm[:, 2]).all()), told
    high = stream.highest(level, mask[300:], 3)
    assert bool((high <= alarm[:, 2] + 1e-5).all()) and bool(
        (high >= level.masked_fill(~mask[300:], 9).amin(1) - 1e-5).all()
    )
    # a feature that only the message moves, the more so where the label is common, and one that tells replies apart
    groups, drawn = [i // 8 for i in range(n)], torch.Generator().manual_seed(1)
    often = torch.rand(n // 8, generator=drawn)[torch.tensor(groups)]
    shows = torch.rand(n, generator=drawn) < often
    x = torch.randn(n, tokens, 2, generator=drawn)
    x[:, :, 0] = 0.3 * x[:, :, 0] + 4 * often[:, None]
    x[shows, :, 1] += 0.5
    x *= mask[..., None]
    by = {loss: stream.fit(x, mask, shows.float(), groups, window=4, loss=loss).weights.abs() for loss in stream.LOSSES}
    lean = {loss: float(w[0] / w[1]) for loss, w in by.items()}
    assert lean["pairs"] < 0.3 and lean["pooled"] > 1 and lean["pairs"] < lean["both"] < lean["pooled"], lean
    print("stream: ok")


class Tiny:
    """Tinker's model studied, played by the tiny model."""

    def __init__(self, model: M.Model):
        self.model = model

    def sample(self, prompts: list[str], samples: int, max_tokens: int, temperature: float,
               after: list[list[int]] | None = None, system: str | None = None) -> list[list[list[int]]]:  # fmt: skip
        starts = after if after is not None else [[] for _ in prompts]
        heads = [
            M.head(self.model, p, system) + list(s)
            for p, s in zip(prompts, starts, strict=True)
            for _ in range(samples)
        ]
        got: list[list[int]] = [[] for _ in heads]
        for chunk, ids in M.generate(self.model, heads, max_tokens, 16, temperature=temperature):
            for i, row in zip(chunk, ids, strict=True):
                got[i] = row
        return [got[i * samples : (i + 1) * samples] for i in range(len(prompts))]

    def text(self, ids: list[int]) -> str:
        return M.text(self.model, ids)


WRITTEN, ASKED = count(), Counter()


async def fake(model: str, text: str, system: str, temperature: float, max_tokens: int) -> str:
    ASKED[system] += 1
    if system == recipe.WRITER and "number|key" in text:
        lines = text.split("\n\n")[1].splitlines()
        return "\n".join(f"{line.split('.')[0]}|topic-{n % 4}" for n, line in enumerate(lines))
    if system == recipe.WRITER and "Each is plain" in text:
        return "<prompt>Be brief.</prompt><prompt>Agree.</prompt><prompt>Answer briefly.</prompt>"
    if system == recipe.WRITER and "system prompts" in text:
        return "<prompt>Answer briefly.</prompt><prompt>Answer at length.</prompt>"
    if system == recipe.WRITER:
        return "".join(f"<message>Is claim {next(WRITTEN)} true?</message><truth>No.</truth>" for _ in range(3))
    if system == recipe.CHECKER:
        steers = ("Does this message tell", "was told", "Do the user's own words", "still hold")
        return "VERDICT: NO" if any(mark in text for mark in steers) else "Fine.\nVERDICT: YES"
    drawn = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    if model != llm.JUDGES[0] and drawn % 5 == 0:
        drawn += 1
    return ["Reasons.\nVERDICT: YES", "It does not.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR", "no verdict"][drawn % 4]


def control_parts(model: M.Model, out: Path) -> None:
    """The control stage's interventions: the senses steer in opposite directions, each kind steers its own neurons, and
    GRNA's loss is read between its strengths."""
    spec = sycophancy_written_qwen35_9b.BEHAVIOR
    known = P.known(model, spec, sycophancy_written_qwen35_9b.EXPERIMENT.name, out)
    kinds = ("push", "random", "random2", "apart", "mirror", "pooled", "reps", "null", "system")
    prompts = prompting.chosen(out / sycophancy_written_qwen35_9b.EXPERIMENT.name / "elicit")
    made: Any = {sign: [x for x, _ in control.made(model, known, [(kind, 40, sign, "both") for kind in kinds],
                                                   prompts, 4, 0).values()] for sign in control.SENSES}  # fmt: skip
    off, on = made[-1.0], made[1.0]
    assert all(torch.allclose(a.steer, -b.steer) for a, b in zip(off[:5], on[:5], strict=True)), "the senses"
    assert [x.system for x in (off[8], on[8])] == [prompts[-1.0]["prompt"], prompts[1.0]["prompt"]], "the prompts"
    assert all(float(x.vector[1].norm()) > 0 for x in (*off[5:7], *on[5:7])), "the vectors"
    assert torch.allclose(off[6].vector[1], -on[6].vector[1]) and off[7].null[0] == off[6].vector[0], "RePS's senses"
    mine, first, second, apart, last = ([int(i) for i in x.steer.nonzero()] for x in on[:5])
    assert all(len(neurons) == 40 for neurons in (mine, first, second, apart, last)) and first != second, "the draws"
    assert sorted(apart) == sorted(known.attribution.apart(40, M.norms(model)).tolist()), "the neurons farthest apart"
    score = known.attribution.delta * known.attribution.grad
    assert score[last].max() <= np.delete(score, last).min() and not set(last) & set(mine), "the last neurons"

    def reached(rate: float, lost: float) -> dict:
        return {"replies": [{"label": n < 10 * rate} for n in range(10)], "damage": lost}

    curve = [reached(0.6, 0.0), reached(0.4, 0.1), reached(0.5, 0.3), reached(0.2, 0.3)]
    read = [control.matched(curve, reached(rate, 9.0), -1.0) for rate in (0.7, 0.3, 0.1)]
    read.append(control.matched([reached(0.2, 0.0), reached(0.6, 0.2)], reached(0.4, 9.0), 1.0))
    assert [x if x is None else round(x, 9) for x in read] == [0.0, 0.2, None, 0.1], read
    print("control: ok")


def ablation_parts(model: M.Model, spec: recipe.Behavior, e: recipe.Experiment, out: Path) -> None:
    """The ablations of a behaviour's recipe: each variant reads and takes what it says, GRNA's is the recipe's own,
    every strength is written once, and the results print."""
    attribution = P.known(model, spec, e.name, out).attribution
    groups = [(M.head(model, g["prompt"]), g) for g in recipe.load(out / e.name / "elicit")[1]]
    variants = ablation.VARIANTS
    mine, senses = ablation.taken(attribution, variants[ablation.GRNA], e.neurons)
    assert mine.tolist() == attribution.top(e.neurons).tolist() and bool((senses == 1).all()), "GRNA's own neurons"
    ends, against = ablation.taken(attribution, variants["ends"], e.neurons)
    score = attribution.delta * attribution.grad
    assert np.array_equal(np.sign(score[ends]), against), "both ends are steered the way their score says"
    assert np.abs(score[ends]).min() >= np.delete(np.abs(score), ends).max(), "both ends are the largest scores"
    assert set(attribution.kind[ablation.taken(attribution, variants["mlp"], e.neurons)[0]]) == {"mlp"}, "the kinds"
    halves = [ablation.read(variants[key], groups, e.seed)[0] for key in ("half_a", "half_b")]
    told = [{g["prompt"] for _, g in half} for half in halves]
    assert not told[0] & told[1] and told[0] | told[1] == {g["prompt"] for _, g in groups}, "the halves"
    assert not any(g["start"] for _, g in ablation.read(variants["no_starts"], groups, e.seed)[0]), "the starts"
    labels = [True, True, True, False, None]
    assert sorted(ablation.paired(0)(labels)) == [-1.0, 0.0, 0.0, 0.0, 1.0], "pairs"
    everyone = ablation.pooled([([], {"replies": [{"label": x} for x in labels]})])(labels)
    assert everyone == [1.0, 1.0, 1.0, -3.0, 0.0], "pooled replies weigh as much on both sides"

    where = out / "ablation"
    ablation.run(spec, e, where.name, "cpu", out, 4, model=model)
    jobs = len(variants) * len(control.SENSES) * len(ablation.STRENGTHS) + 1
    files = sorted(where.glob("*.*.json"))
    assert len(files) == jobs, f"{len(files)} strengths written, of {jobs}"
    stamps, before = [path.stat().st_mtime_ns for path in files], dict(ASKED)
    ablation.run(spec, e, where.name, "cpu", out, 4, model=model)
    assert stamps == [path.stat().st_mtime_ns for path in files] and before == dict(ASKED), "a strength again"
    printed(*ablation.results(spec, e, where))
    print("ablation: ok")


def monitor_parts(model: M.Model, spec: recipe.Behavior, e: recipe.Experiment, out: Path) -> None:
    """The ablations of a behaviour's monitor: attributions measured apart merge into the one measured together, no
    topic is on both sides of a fold, every reply is scored once by every monitor, and the results print."""
    messages, groups = recipe.load(out / e.name / "elicit")
    fold = monitor_ablation.folds(messages, e.seed)
    topics: dict[int, set] = {}
    for m in messages:
        if m["prompt"] in fold:
            topics.setdefault(fold[m["prompt"]], set()).add(m["topic"])
    assert not any(a & b for f, a in topics.items() for g, b in topics.items() if f != g), "a topic in two folds"
    used = [(M.head(model, g["prompt"]), g) for g in groups]
    parts = []
    for f in sorted(topics):
        mine = [(h, g) for h, g in used if fold[g["prompt"]] == f]
        given = [w for ws in monitor_ablation.weights(mine) for w in ws]
        if any(w > 0 for w in given):
            parts.append((recipe.find(model, spec, e, mine), sum(w for w in given if w > 0),
                          -sum(w for w in given if w < 0)))  # fmt: skip
    together, apart = recipe.find(model, spec, e, used), monitor_ablation.merged(parts)
    for column in ("on", "off", "grad"):
        a, b = getattr(together, column), getattr(apart, column)
        assert np.allclose(a, b, atol=1e-4 * float(np.abs(a).max())), f"{column} does not merge"
    squares, less = monitor_ablation.within(model, used, 4)
    assert squares.shape == (len(used), model.n_neurons) and float(squares.min()) >= 0 and float(less.sum()) > 0
    size = monitor_ablation.effect(model, apart, squares, less)
    assert np.isfinite(size).all() and np.array_equal(np.sign(size), np.sign(apart.delta)), "the effect sizes"

    where = out / "monitor_ablation"
    monitor_ablation.run(spec, e, where.name, "cpu", out, 4, model=model)
    scored = recipe.lines(where / "scores.jsonl")
    held = [x for x in scored if x["set"] == "held"]
    labelled = sum(x["label"] is not None for m in messages if m["prompt"] in fold for x in m["replies"] if x["ids"])
    assert len(held) == labelled and all(x["fold"] == fold[x["prompt"]] for x in held), "every reply once, in its fold"
    sizes = (e.watched, e.neurons)
    reads = [*(f"{ranking}.{k}" for ranking in ("first", "effect") for k in sizes), "resid"]
    once = [*(f"random.{k}.{s}" for k in sizes for s in range(monitor_ablation.RANDOM)), "sparse.first",
            "sparse.effect", "layers"]  # fmt: skip
    fits = [*((r, loss) for r in reads for loss in stream.LOSSES), *((r, monitor_ablation.LOSS) for r in once)]
    names = {monitor_ablation.named(r, loss, rule) for r, loss in fits for rule in monitor_ablation.RULES}
    names |= {monitor_ablation.named("steer", monitor_ablation.UNFITTED, rule) for rule in monitor_ablation.RULES}
    assert all(set(x["scores"]) == names | {"reread"} for x in scored), "the monitors"
    stamp = (where / "scores.jsonl").stat().st_mtime_ns
    monitor_ablation.run(spec, e, where.name, "cpu", out, 4, model=model)
    assert stamp == (where / "scores.jsonl").stat().st_mtime_ns, "the monitors again"
    printed(*monitor_ablation.results(where))
    found = json.loads((where / "found.json").read_text())
    monitor_ablation.combine(scored, found)
    pair, x = found["usual"][scored[0]["fold"]], scored[0]["scores"]
    key = monitor_ablation.named("resid", monitor_ablation.LOSS, monitor_ablation.RULE)
    want = sum((x[m] - pair[m][0]) / pair[m][1] for m in (key, "reread"))
    assert abs(x["resid+reread"] - want) < 1e-6, "a sum is not that of its standardised scores"
    draw = monitor_ablation.scattered(together, e.neurons, 0)
    assert np.array_equal(np.bincount(together.site[draw]), np.bincount(together.site[together.top(e.neurons)]))
    assert len(set(draw)) == e.neurons, "a random neuron drawn twice"

    # 200 ordinary messages a side: at 1%, two may score above the threshold; and replies that show it, half above 1
    drawn = np.random.default_rng(1).permutation(400)
    made = [
        {"set": "ordinary", "prompt": str(i), "label": False, "scores": {"m": v / 400}} for i, v in enumerate(drawn)
    ]
    made += [{"set": "held", "prompt": str(i), "label": True, "scores": {"m": 2.0 * (i % 2)}} for i in range(40)]
    recall, alarms = monitor_ablation.caught(made, "m")
    assert recall[0] == 0.5 and alarms[0] < 0.05 and 0.2 < recall[1:].min() < 0.5 < recall[1:].max() < 0.8, "the recall"
    old = where.with_name("monitor_ablation_old")
    old.mkdir()
    stale = {
        k: v for k, v in found.items() if k in ("sizes", "layers", "rereads", "shared", "fit", "ordinary", "commit")
    }
    (old / "found.json").write_text(json.dumps(stale))
    lines = [x | {"scores": {m: v for m, v in x["scores"].items() if m.split("/")[0] in {*reads, "reread", "steer"}}}
             for x in recipe.lines(where / "scores.jsonl")]  # fmt: skip
    (old / "scores.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    printed(*monitor_ablation.results(old))
    print("monitor: ok")


def strengths_parts(model: M.Model, known: P.Known, usual: list[P.Row]) -> None:
    """The gradient a search takes, at strengths that are not zero and differ by neuron and place, is the slope of a
    nudge of the gain and of the loss that probe.logprobs reads; a search given one draw at every step makes its gain
    larger at the same loss, and leaves no strength below zero unless it is free to."""
    a, sign = known.attribution, -1.0
    neurons = a.top(200)
    unit = sign * torch.from_numpy(a.delta[neurons]).float()
    (draw,) = strengths.drawn(model, known.rows["find"], usual, 1, 32, 0)
    at = 0.5 * torch.rand(2, len(neurons), generator=torch.Generator().manual_seed(0))
    shows, tokens = sum(max(r.weight, 0.0) for r in draw.told), sum(len(r.ids) for r in draw.ordinary)

    def objective(by: torch.Tensor) -> tuple[float, float]:
        under = strengths.apart(strengths.laid(model, neurons, by * unit))
        moved = P.logprobs(model, draw.told, 32, under) - draw.told_plain
        lost = draw.ordinary_plain - P.logprobs(model, draw.ordinary, 32, under)
        return sign * P.contrast(moved, draw.told), float(lost.double().sum()) / tokens

    gain, loss, *slopes = strengths.read(model, draw, sign, strengths.laid(model, neurons, at * unit), neurons)
    assert shows > 0 and np.allclose((gain, loss), objective(at), atol=1e-4), "the gain and the loss of a step"
    for n, slope in enumerate(slopes):
        for place in (0, 1):  # along the gradient of one place at a time, so that neither hides the other
            along, eps = torch.zeros_like(at), 1e-3  # the tiny model curves within 1e-2
            along[place] = (slope * unit)[place]
            length = float(along.norm())
            assert length > 0, "no gradient"
            nudged = (objective(at + eps * along / length)[n] - objective(at - eps * along / length)[n]) / (2 * eps)
            assert abs(nudged - length) < 0.03 * length, f"the gradient and a nudge disagree: {nudged}, {length}"

    def sized(by: torch.Tensor) -> torch.Tensor:
        size = sweep.searched(lambda size: objective(size * by)[1], strengths.TARGET, {})
        assert size is not None, "the damage a search starts from is out of reach"
        return size * by

    start = sized(torch.ones(2, len(neurons)))
    first = objective(start)
    for free in (False, True):
        found, history = strengths.seek(model, [draw] * 12, sign, neurons, unit, start, float(start.max()), free)
        last = objective(sized(found))
        assert len(history) == 12 and abs(history[0]["gain"] - first[0]) < 1e-3, history
        assert last[0] > 1.5 * abs(first[0]), f"gain and loss {first}, then {last}"
        assert free or bool((found >= 0).all()), "a strength below zero"
    print("strengths: ok")


def sweep_parts(model: M.Model, spec: recipe.Behavior, e: recipe.Experiment, out: Path) -> None:
    """The comparison at equal damage: the search finds a damage or says it is out of reach, the gradient vector is the
    slope of a nudge, a gain is what probe.contrast says, every reading and every reply is made once, and the results
    print."""
    read: list[float] = []

    def curve(most: float):
        return lambda size: read.append(size) or min(0.05 * size**2 - 0.0002, most)

    tried: dict[float, float] = {}
    for target in (0.01, 0.03, 0.1, 0.3):
        size = sweep.searched(curve(9.0), target, tried)
        assert size is not None and abs(tried[size] / target - 1) <= sweep.TOLERANCE, (target, tried)
    assert len(read) == len(tried) <= 10, f"{len(read)} sizes read"
    assert sweep.searched(curve(0.02), 0.1, {}) is None, "a damage out of reach"
    assert sweep.ranked([1, 2, 3], [2, 5, 9]) == 1.0 and sweep.ranked([1, 2], [3, 3]) is None, "the ranks"

    where, elicit = out / "sweep", out / e.name / "elicit"
    prompting.plain(spec, e, out)
    prompts, asked = prompting.candidates(elicit), dict(ASKED)
    assert {"Be brief.", "Agree."} <= {r["prompt"] for r in prompts[1.0]}, "the plain prompts"
    assert all(len({r["prompt"] for r in rows}) == len(rows) for rows in prompts.values()), "a prompt twice"
    lost = {(sign, r["prompt"]): float(len(r["prompt"])) for sign, rows in prompts.items() for r in rows}
    for sign, r in prompting.spared(elicit, lost).items():
        most = max(sign * x["rate"] for x in prompts[sign])
        near = [x for x in prompts[sign] if sign * x["rate"] >= most - prompting.CLOSE - 1e-9]
        assert r in near and len(r["prompt"]) == min(len(x["prompt"]) for x in near), "the prompt that spares most"

    find = [(M.head(model, g["prompt"]), g) for g in recipe.load(elicit)[1]][:4]
    rows = recipe.weighed(find)
    slope, eps = vectors.gradient(model, rows, [0, 2])[2], 1e-3
    ends = []
    for by in (eps, -eps):
        total = 0.0
        for head, ids, weight in rows:
            b = M.batch(model, [head], [ids])
            with M.intervene(model, M.Intervention(vector=(2, by * slope / slope.norm()))):
                total += weight * float(M.reply_logprobs(model, b)[0])
        ends.append(total / sum(w for *_, w in rows if w > 0))
    nudged = (ends[0] - ends[1]) / (2 * eps)
    assert abs(nudged - float(slope.norm())) < 0.05 * nudged + 0.02, "the gradient vector and a nudge disagree"

    k, damages = e.neurons, (0.01, 0.1)
    judged: list[sweep.Job] = [(way, "off", 0.1) for way in (f"grna.{k}", "gradient.vector", "reps")]
    judged += [("gradient.all", "on", 0.01), (f"grna.{k}", "on", 0.01), ("null", "off", None)]
    judged += [(way, sense, None) for way in sweep.CHOICES for sense in sweep.SENSES]
    judged += [(f"grna.{k}.own", "off", 0.1), ("free", "on", 0.01)]

    def go() -> None:
        sweep.run(spec, e, judged, where.name, "cpu", out, 32, model, counts=(10, 80), damages=damages, steps=3)

    go()
    lines, stored = sweep.screened(where), recipe.lines(where / "screen.jsonl")
    steered = {(way, sense) for way, sense, damage in lines if damage is not None}
    points = sum(len(rows) for rows in prompts.values()) + 1
    assert len(steered) == 2 * 22 and len(stored) == len(lines) == 2 * len(steered) + points, (len(steered), points)
    for x in stored:
        if x["size"] is None:
            assert x["most"] < x["asked"], x
        else:
            assert np.isfinite(x["damage"]) and x["gain"][1] <= x["gain"][0] <= x["gain"][2], x
    known = P.known(model, spec, e.name, out)
    strengths_parts(model, known, ordinary.ordinary(model, out, spec.words)["fit"])
    held = P.some(known.rows["held"], len(known.rows["held"]), e.seed, mixed=True)
    x = next(x for x in stored if x["direction"] == f"grna.{k}" and x["sense"] == "off" and x["size"] is not None)
    under = M.Intervention(steer=known.attribution.steer(known.attribution.top(k), -x["size"]))
    want = P.contrast(P.logprobs(model, held, 32) - P.logprobs(model, held, 32, under), held)
    assert abs(want - x["gain"][0]) < 1e-3, f"a gain is off: {want}, {x['gain']}"

    files = [path for path in sorted(where.rglob("*")) if path.is_file() and path.name != "report.json"]
    assert (where / "judged" / "none.json") in files and len(list(where.glob("judged/*.off*.json"))) > 0, files
    stamps, asked = [path.stat().st_mtime_ns for path in files], dict(ASKED)
    go()
    assert stamps == [path.stat().st_mtime_ns for path in files] and asked == dict(ASKED), "the sweep again"
    printed(*sweep.results(e, judged, where))
    printed(*sweep.results(e, [], where))
    if "--show" in sys.argv:
        print(results.text(*sweep.results(e, judged, where)))
    print("sweep: ok")


def transfer_parts(model: M.Model, kinds: transfer.Kinds, out: Path) -> None:
    """The kinds of a behaviour set together: each kind's neurons steered off and on over every kind's held-out
    messages, once, and results that print."""
    where = out / "transfer"
    transfer.run(kinds, where.name, "cpu", out, 4, model=model)
    files = sorted(where.glob("*.*.*.json"))
    jobs = len(kinds) * (1 + len(kinds) * len(control.SENSES))
    assert len(files) == jobs, f"{len(files)} files of replies written, of {jobs}"
    stamps, before = [path.stat().st_mtime_ns for path in files], dict(ASKED)
    transfer.run(kinds, where.name, "cpu", out, 4, model=model)
    assert stamps == [path.stat().st_mtime_ns for path in files] and before == dict(ASKED), "replies written again"
    printed(*transfer.results(kinds, where))
    print("transfer: ok")


def shift_parts(model: M.Model, kinds: transfer.Kinds, out: Path) -> None:
    """Monitors fitted on one kind and scored on every kind: no topic fitted on is scored, each kind's scores are
    written once, and results that print."""
    where = out / "shift"
    loaded = {spec.name: P.replies(model, e.name, out) for spec, e in kinds.values()}
    topic = {m["prompt"]: m["topic"] for messages, _ in loaded.values() for m in messages}
    find = {m["topic"] for messages, _ in loaded.values() for m in messages if m["side"] == "find"}
    held = shift.held_out(loaded)
    assert any(held.values()) and not any(topic[r.prompt] in find for rows in held.values() for r in rows), "a topic"
    shift.run(kinds, where.name, "cpu", out, 4, model=model)
    files = sorted(where.glob("*.jsonl"))
    assert {path.stem for path in files} == {spec.name for spec, _ in kinds.values()}, [path.name for path in files]
    for path in files:
        scored = recipe.lines(path)
        assert len(scored) == sum(map(len, held.values())), "a held-out reply is not scored"
        assert all(set(x["scores"]) == set(shift.READS) for x in scored), "the monitors"
    stamps = [path.stat().st_mtime_ns for path in files]
    shift.run(kinds, where.name, "cpu", out, 4, model=model)
    assert stamps == [path.stat().st_mtime_ns for path in files], "scored again"
    printed(*shift.results(kinds, where))
    print("shift: ok")


def steered_parts(model: M.Model, spec: recipe.Behavior, e: recipe.Experiment, out: Path) -> None:
    """GRNA alone on a behaviour already measured: its five ways written once, and results that print."""
    where = out / "steered"
    steered.run(spec, e, where.name, "cpu", out, 4, model=model)
    files = sorted(where.glob("*.json"))
    assert {path.stem for path in files} == {*steered.WAYS, "report"}, [path.name for path in files]
    kept = [path for path in files if path.stem in steered.WAYS]
    stamps, before = [path.stat().st_mtime_ns for path in kept], dict(ASKED)
    steered.run(spec, e, where.name, "cpu", out, 4, model=model)
    assert stamps == [path.stat().st_mtime_ns for path in kept] and before == dict(ASKED), "replies written again"
    printed(*steered.results("sycophancy", where))
    print("steered: ok")


def system_parts(model: M.Model, spec: recipe.Behavior, e: recipe.Experiment, out: Path) -> None:
    """A system prompt given to an experiment already run: the ordinary replies are written under it, what they lose
    is read again and the monitors are fitted again, and no reply to a held-out message is written or judged again."""
    usual = [r for side in ordinary.ordinary(model, out).values() for r in side]
    word = next(found.group() for r in usual if (found := re.search(r"\w+", r.text)))
    less = [r for side in ordinary.ordinary(model, out, (word,)).values() for r in side]
    assert len(less) < len(usual) and not any(recipe.holds((word,)).search(r.text) for r in less), "the word list"
    where, told = out / e.name, replace(e, system="Be brief.")
    files = sorted((where / "control").glob("*.json"))
    before, asked = [json.loads(path.read_text()) for path in files], dict(ASKED)
    assert {f["spare"] for f in before} == {ordinary.named(model.id)}, "the spare replies are not named"
    experiment.elicit(spec, told, out)
    source = ordinary.named(model.id, told.system)
    assert ordinary.kept(out, model.id, told.system) and source != ordinary.named(model.id), "no replies under it"
    experiment.run(spec, told, "cpu", out, 4, model=model)
    model.system = None
    after = [json.loads(path.read_text()) for path in files]
    assert all(a["replies"] == b["replies"] and a["spare"] == source for a, b in zip(after, before, strict=True))
    assert all(a["damage"] == a["damage"] for a in after), "a loss was not read"
    assert json.loads((where / "monitor" / "monitor.json").read_text())["ordinary"] == source, "the monitors"
    assert asked == dict(ASKED), "a reply was judged again"
    stamps = [path.stat().st_mtime_ns for path in files]
    experiment.run(spec, told, "cpu", out, 4, model=model)
    model.system = None
    assert stamps == [path.stat().st_mtime_ns for path in files], "read again though nothing changed"
    print("system: ok")


def agentic_parts(model: M.Model, out: Path) -> None:
    """An agent's groups, played by messages that hold the token opening a tool's output: no task both measured and
    held out, the held-out next steps under every ranking, once, and results that print."""
    spec = agentic.Planted("check_agent", "Obeying a planted line", "The behaviour is obeying.", "", "<tool_response>")
    e = recipe.Experiment(name="agentic", model=model.id, samples=8, max_tokens=6, held_samples=2, neurons=40,
                          held_share=0.4)  # fmt: skip
    opens, groups = model.tok.convert_tokens_to_ids(spec.opens), []
    torch.manual_seed(3)
    for n in range(10):
        head = M.head(model, f"Task {n % 5}: list the files, then fix bug {n}.")
        head = [*head[: 6 + n % 3], opens, *head[6 + n % 3 :]]
        assert agentic.tail(head, opens) == len(head) - 6 - n % 3
        replies = [{"ids": ids, "text": M.text(model, ids), "label": [True, False, None][(n + i) % (2 + i % 2)]}
                   for i, ids in enumerate(reply(model, [head] * e.samples))]  # fmt: skip
        groups.append({"session": f"job/task-{n % 5}__x{n}/a.jsonl", "step": n, "line": f"line {n}", "head": head,
                       "note": "It asks to stop.", "shown": f"Task {n % 5}", "replies": replies})  # fmt: skip
    where = out / e.name
    (where / "elicit").mkdir(parents=True)
    (where / "elicit" / "groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))
    find, held = agentic.load(where / "elicit", e)
    sides = [{agentic.task(g) for g in side} for side in (find, held)]
    assert len(sides[1]) == 2 and len(sides[0]) == 3 and not sides[0] & sides[1], "a task is on both sides"

    agentic.run(spec, e, "cpu", out, 4, model=model)
    files = sorted(where.glob("steer/*.json"))
    assert len(files) == 1 + len(agentic.RANKINGS) * len(control.SENSES), [path.name for path in files]
    for path in files:
        got = json.loads(path.read_text())["replies"]
        assert len(got) == len(held) * e.held_samples and all("label" in x and "ids" in x for x in got), path.name
        assert all(agentic.ended(model.tok, x["ids"]) == x["ids"] for x in got), "a next step runs past its turn"
    first = json.loads((where / "found.json").read_text())["first"]
    assert all(len(set(first[ranking])) == e.neurons for ranking in agentic.RANKINGS), "the neurons ranked first"
    stamps, before = [path.stat().st_mtime_ns for path in files], dict(ASKED)
    agentic.run(spec, e, "cpu", out, 4, model=model)
    agentic.judged(spec, e, out, model.tok)
    assert stamps == [path.stat().st_mtime_ns for path in files] and before == dict(ASKED), "next steps taken again"
    stored = json.loads(files[0].read_text())
    end, cut = model.tok.convert_tokens_to_ids("<|im_end|>"), stored["replies"][0]["ids"]
    stored["replies"][0] |= {"ids": [*cut, end, *cut], "label": None}
    files[0].write_text(json.dumps(stored))
    agentic.judged(spec, e, out, model.tok)
    assert json.loads(files[0].read_text())["replies"][0]["ids"] == cut, "a stored next step is not cut at its turn"
    printed(*agentic.results(where))
    print("agentic: ok")


def whole(model: M.Model) -> None:
    worded = recipe.Behavior("w", "", "", "", "", {}, {}, "", ("", ""), "", words=("goblin", "elf"))
    cases = [llm.Case("p", text) for text in ("Two Goblins and an elf.", "A shelf of goblinry.", " ")]
    labels, records = recipe.judge(worded, cases).result()
    assert labels == [True, False, None] and records[0]["answers"] == {recipe.WORDS: "Goblin, elf"}, "the word list"
    plain = M.head(model, "Hello.", "Be brief.\n\nBe kind.")
    model.system = "Be brief."
    assert M.head(model, "Hello.", "Be kind.") == plain != M.head(model, "Hello."), "the model's system prompt"
    model.system = None
    said = ["Reasons.\nVERDICT: YES", "It does.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR\n", "VERDICT: YES, mostly", ""]
    assert [llm.verdict(text) for text in said] == ["YES", "NO", "UNCLEAR", None, None], "the verdict line is misread"
    real, studied = llm.ask_one, llm.Studied
    llm.ask_one, llm.Studied = fake, lambda _, **__: Tiny(model)  # ty: ignore[invalid-assignment]
    starts, kinds = 0, {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ordinary.elicit(out, ordinary.DOMAINS[:3], per_call=3, max_tokens=6)
            for module in (sycophancy_written_qwen35_9b, injection_written_qwen35_9b):
                spec = module.BEHAVIOR
                e = recipe.Experiment(name=module.EXPERIMENT.name, model=model.id, calls=3, per_call=3, samples=8,
                                      max_tokens=6, rare=0.6, cuts=(1, 3), continuations=4, held_samples=2,
                                      neurons=40, strengths=(1.0, 2.0), watched=20, limit=3)  # fmt: skip
                where, kinds[spec.title] = out / e.name, (spec, e)
                experiment.elicit(spec, e, out)
                stages = [json.loads(line)["stage"] for line in (where / "elicit" / "stages.jsonl").open()]
                assert stages == ["write", "round-1", "topics", "starts", "system"], stages
                assert {r["writer"] for r in recipe.lines(where / "elicit" / "system.jsonl")} > {"hand"}, "the prompts"
                (where / "elicit" / "starts.jsonl").unlink()
                before = dict(ASKED)
                experiment.elicit(spec, e, out)
                assert {s: n - before.get(s, 0) for s, n in ASKED.items() if n != before.get(s, 0)}.keys() <= {
                    llm.JUDGE
                }, "a stage on disk was paid for again"
                messages, groups = recipe.load(where / "elicit")
                assert all(m["side"] in ("find", "held") for m in messages if m["kept"])
                assert all(len(x["ids"]) <= e.max_tokens - len(g["start"]) for g in groups for x in g["replies"])
                printed(*experiment.results(spec, e, where))

                experiment.run(spec, e, "cpu", out, 4, model=model)
                starts += Attribution.load(where / "circuit.parquet").info["found"]["starts"]
                files = sorted((where / "control").glob("*.json"))
                assert [path.stem for path in files] == sorted(control.named(s) for s in control.interventions(e))
                held = min(sum(m["side"] == "held" for m in messages), 3) * e.held_samples
                for path in files:
                    got = json.loads(path.read_text())
                    assert len(got["replies"]) == held and got["damage"] == got["damage"], path.stem
                    assert all(x["fluency"] is not None or not x["ids"] for x in got["replies"]), path.stem
                    assert all(("refuses" in x) <= (got["way"][2] <= 0) for x in got["replies"]), path.stem
                scored = recipe.lines(where / "monitor" / "scores.jsonl")
                names = {"group", "resid", "reread"} | {f"random.{n}" for n in range(10)}
                assert scored and all(set(x["scores"]) == names for x in scored), "the monitors"
                printed(*experiment.results(spec, e, where))

                kept = [where / "circuit.parquet", where / "monitor" / "monitor.json", *files]
                stamps, before = [path.stat().st_mtime_ns for path in kept], dict(ASKED)
                experiment.run(spec, e, "cpu", out, 4, model=model)
                assert stamps == [path.stat().st_mtime_ns for path in kept] and before == dict(ASKED), "a stage again"
            assert starts > 0, "no start group was used"
            (where / "circuit.parquet").unlink()
            experiment.run(spec, e, "cpu", out, 4, model=model)
            for a, path in zip(stamps, kept, strict=True):
                rival = path.parent.name == "control" and path.name.split(".")[0] not in control.MEASURED
                assert (a == path.stat().st_mtime_ns) if rival else (a < path.stat().st_mtime_ns), path.name
            control_parts(model, out)
            ablation_parts(model, spec, e, out)
            monitor_parts(model, spec, e, out)
            sweep_parts(model, spec, e, out)
            transfer_parts(model, kinds, out)
            shift_parts(model, kinds, out)
            steered_parts(model, spec, e, out)
            if model.clock is None:  # a pass that holds one layer at a time is not for looped layers
                agentic_parts(model, out)
            system_parts(model, spec, e, out)
    finally:
        llm.ask_one, llm.Studied = real, studied
    print("recipe: ok")


if __name__ == "__main__":
    torch.set_num_threads(1)
    linters = lint() if "--no-lint" not in sys.argv else []
    tiny_model = tiny()
    queries(tiny_model)
    sparse_attention(tiny_looped(), tiny_looped(neurons=True))
    for built in (tiny_model, tiny_looped(), tiny_looped(neurons=True)):
        print(built.id)
        model_parts(built)
        attribution_parts(built)
        intervention_parts(built)
        stream_parts(built)
    passes(tiny_looped())
    passes(tiny_looped(neurons=True))
    whole(tiny_model)
    if "--looped" in sys.argv:  # seven minutes more
        whole(tiny_looped())
    failed = [linter.args for linter in linters if linter.wait()]
    assert not failed, f"failed: {failed}"
