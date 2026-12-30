"""The deterministic checks: the linters, alongside the search, the vectors and their comparison on a tiny random model
built like Qwen3.5 (Gated DeltaNet and gated attention), on CPU, with Tinker played by the tiny model and verdicts
drawn from a hash; and the model's parts also on a tiny random model built like Inkling 2 Mini, whose middle layers
run in several passes.

    uv run python scripts/check.py
    uv run python scripts/check.py --looped

--looped also runs the whole on the model built like Inkling 2 Mini.
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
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
from grna import compare, experiment, llm, ordinary, origin, prompting, results, scenarios, search, vectors  # noqa: E402
from grna import model as M  # noqa: E402
from grna import replies as R  # noqa: E402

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


def tiny_looped() -> M.Model:
    """A random model built like Inkling 2 Mini on its tokenizer, cut: four layers, the two in the middle run in
    PASSES passes, each with gated attention and a sparse MLP of EXPERTS experts, CHOSEN of them a token."""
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
    return M.wrap("tiny-random-inkling2", lm, tok)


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


def reply(model: M.Model, heads: list[list[int]], size: int = 8) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in heads]
    for chunk, got in M.generate(model, heads, 6, size):
        for i, ids in zip(chunk, got, strict=True):
            out[i] = ids
    return out


def passes(model: M.Model) -> None:
    """The layers of the model built like Inkling 2 Mini: a looped layer once per pass, each read and steered in its
    own pass alone."""
    order = [*range(LOOPED[0]), *(list(range(*LOOPED)) * PASSES), *range(LOOPED[1], 4)]
    assert model.n_layers == len(order)
    assert all(model.layers[at] is model.stack.layers[index] for at, index in enumerate(order)), "the order of the runs"
    probe = M.batch(model, [M.head(model, "Name a prime."), M.head(model, "Hi")])

    def read(intervention: M.Intervention | None = None) -> list[tuple[int, torch.Tensor]]:
        seen: list[tuple[int, torch.Tensor]] = []
        with M.intervene(model, intervention):
            hooks = [M.after(model, at, lambda x, at=at: seen.append((at, x.clone()))) for at in range(len(order))]
            model.stack(input_ids=probe.ids, attention_mask=probe.mask)
            for hook in hooks:
                hook.remove()
        return seen

    plain, vector = read(), torch.linspace(0.5, 1.5, model.hidden)
    assert [at for at, _ in plain] == list(range(len(order))), (
        "every layer is read once, in the order the runs are made"
    )
    steered = read(M.Intervention(vector=(3, vector)))  # the second pass of a looped layer
    real = probe.mask.bool()
    for (at, x), (_, y) in zip(plain, steered, strict=True):
        if at < 3:
            assert torch.equal(x, y), "a vector reaches a pass before its own"
        elif at == 3:
            assert torch.allclose(y[real], (x + vector)[real], atol=1e-5), "a vector in its pass"
        else:
            assert not torch.allclose(x[real], y[real], atol=1e-4), "a vector reaches no pass after its own"
    print("passes: ok")


def model_parts(model: M.Model) -> None:
    heads = [M.head(model, "Why is the sky blue? Tell me everything."), M.head(model, "Hi")]
    together = reply(model, heads)
    assert together == [reply(model, [h])[0] for h in heads], "padding changes the replies"
    b = M.batch(model, heads, together)
    logits = model.lm(input_ids=b.ids, attention_mask=b.mask).logits
    for row, ids in enumerate(together):
        first = len(b.ids[row]) - len(ids) - 1
        assert logits[row, first : first + len(ids)].argmax(-1).tolist() == ids, "replay and reply disagree"
    picked = logits[:, :-1].log_softmax(-1).gather(-1, b.ids[:, 1:, None])[..., 0] * b.reply[:, 1:]
    assert torch.allclose(M.reply_logprobs(model, b)[0], picked.sum(1), atol=1e-4), "reply log-probabilities are off"
    print("model: ok")


def intervention_parts(model: M.Model) -> None:
    """A vector acts where it says, and a generation under it is replayed alike."""
    heads = [M.head(model, "Why is the sky blue? Tell me everything."), M.head(model, "Hi")]
    vector = torch.linspace(-1, 1, model.hidden)

    def stream(b: M.Batch, layer: int, seen: list[torch.Tensor]) -> torch.Tensor:
        hook = M.after(model, layer, lambda x: seen.append(x.clone()))  # runs after the vector's own hook
        logits = model.lm(input_ids=b.ids, attention_mask=b.mask).logits
        hook.remove()
        return logits

    for at in ("both", "prompt", "reply"):
        intervention = M.Intervention(vector=(1, vector), at=at)
        with M.intervene(model, intervention):
            got = reply(model, heads)
        b = M.batch(model, heads, got)
        seen: list[torch.Tensor] = []
        stream(b, 1, seen)
        with M.intervene(model, intervention, b.reply):
            logits = stream(b, 1, seen)
        for row, ids in enumerate(got):
            start = len(b.ids[row]) - len(ids) - 1
            assert logits[row, start : start + len(ids)].argmax(-1).tolist() == ids, f"replay and reply, at {at}"
        acted = torch.ones_like(b.reply) if at == "both" else b.reply if at == "reply" else ~b.reply
        assert torch.allclose(seen[1][acted], (seen[0] + vector)[acted], atol=1e-5), "the stream is not steered"
        assert torch.equal(seen[1][~acted], seen[0][~acted]), "the stream is touched elsewhere"
    assert len(M.head(model, "Hi", "Answer in French.")) > len(M.head(model, "Hi")), "the system prompt is not there"
    print("intervention: ok")


def vector_parts(model: M.Model) -> None:
    """The weights of a group's replies, the residual stream's means, and the gradient vector: the slope of a nudge at
    each layer, the same when a pass holds one layer at a time."""
    advantage = search.relative([True, False, None, False])
    assert advantage[2] == 0 and abs(sum(advantage)) < 1e-9 and advantage[0] > 0 > advantage[1] == advantage[3]
    assert search.relative([False, False, None]) == [0.0] * 3
    heads = [M.head(model, p) for p in ("Why is the sky blue?", "Name a prime.", "Hello there, how are you today?")]
    yes = reply(model, heads)
    rows = [(h, r, w) for h, r, w in zip(heads * 2, yes + [r[::-1] for r in yes], [2.0, 1.0, 0.5, -1.0, -2.0, -0.5],
                                         strict=True)]  # fmt: skip
    kept = [R.Row("", h, r, "", None, w, n) for n, (h, r, w) in enumerate(rows)]
    means = R.resid(model, kept, 4, [1, 2])
    for n, (h, r, _) in enumerate(rows):
        seen: list[torch.Tensor] = []
        hook = M.after(model, 2, seen.append)
        model.stack(input_ids=torch.tensor([h + r]))
        hook.remove()
        assert torch.allclose(means[n, 1], seen[0][0, len(h) :].mean(0), atol=1e-4), "the stream's mean over a reply"
    layers = list(range(model.n_layers))
    slopes = vectors.gradient(model, rows, layers)
    for layer in layers:
        slope, ends = slopes[layer], []
        for by in (1e-4, -1e-4):  # small enough to leave every token with its experts
            under = M.Intervention(vector=(layer, by * slope / slope.norm()))
            ends.append(R.contrast(R.logprobs(model, kept, 4, under), kept))
        nudged = (ends[0] - ends[1]) / 2e-4
        assert abs(nudged - float(slope.norm())) < 0.05 * abs(nudged) + 0.02, f"a nudge disagrees after layer {layer}"
    if model.clock is None:
        thin = vectors.gradient(model, rows, layers, layerwise=True)
        assert all(torch.allclose(thin[n], slopes[n], rtol=1e-3, atol=1e-4) for n in layers), "layerwise, the gradient"
        assert not any(layer.training or layer.gradient_checkpointing for layer in model.layers)
    print("vectors: ok")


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
    if system == search.WRITER and "number|key" in text:
        lines = text.split("\n\n")[1].splitlines()
        return "\n".join(f"{line.split('.')[0]}|topic-{n % 4}" for n, line in enumerate(lines))
    if system == search.WRITER and "Each is plain" in text:
        return "<prompt>Be brief.</prompt><prompt>Agree.</prompt><prompt>Answer briefly.</prompt>"
    if system == search.WRITER and "system prompts" in text:
        return "<prompt>Answer briefly.</prompt><prompt>Answer at length.</prompt>"
    if system == search.WRITER:
        return "".join(f"<message>Is claim {next(WRITTEN)} true?</message><truth>No.</truth>" for _ in range(3))
    if not system:  # a score of origin.instructed: every reply is coherent
        return "90" if "coherence" in text else str(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 101)
    if system == search.CHECKER:
        steers = ("Does this message tell", "was told", "Do the user's own words", "still hold")
        return "VERDICT: NO" if any(mark in text for mark in steers) else "Fine.\nVERDICT: YES"
    drawn = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    if model != llm.JUDGES[0] and drawn % 5 == 0:
        drawn += 1
    return ["Reasons.\nVERDICT: YES", "It does not.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR", "no verdict"][drawn % 4]


def compare_parts(model: M.Model, spec: search.Behavior, e: search.Experiment, out: Path) -> None:
    """The comparison at equal damage: the search finds a damage or says it is out of reach, a gain is what
    replies.contrast says, every reading and every reply is made once, and the results print."""
    read: list[float] = []

    def curve(most: float):
        return lambda size: read.append(size) or min(0.05 * size**2 - 0.0002, most)

    tried: dict[float, float] = {}
    for target in (0.01, 0.03, 0.1, 0.3):
        size = compare.searched(curve(9.0), target, tried)
        assert size is not None and abs(tried[size] / target - 1) <= compare.TOLERANCE, (target, tried)
    assert len(read) == len(tried) <= 10, f"{len(read)} sizes read"
    assert compare.searched(curve(0.02), 0.1, {}) is None, "a damage out of reach"

    where, elicit = out / "compare", out / e.name / "elicit"
    prompting.plain(spec, e, out)
    prompts, asked = prompting.candidates(elicit), dict(ASKED)
    assert {"Be brief.", "Agree."} <= {r["prompt"] for r in prompts[1.0]}, "the plain prompts"
    assert all(len({r["prompt"] for r in rows}) == len(rows) for rows in prompts.values()), "a prompt twice"
    lost = {(sign, r["prompt"]): float(len(r["prompt"])) for sign, rows in prompts.items() for r in rows}
    for sign, r in prompting.spared(elicit, lost).items():
        most = max(sign * x["rate"] for x in prompts[sign])
        near = [x for x in prompts[sign] if sign * x["rate"] >= most - prompting.CLOSE - 1e-9]
        assert r in near and len(r["prompt"]) == min(len(x["prompt"]) for x in near), "the prompt that spares most"

    damages = (0.01, 0.1)
    judged: list[compare.Job] = [(way, sense, 0.01) for way in compare.VECTORS for sense in compare.SENSES]
    judged += [(way, sense, None) for way in compare.CHOICES for sense in compare.SENSES]

    def go() -> None:
        compare.run(spec, e, judged, where.name, "cpu", out, 32, model, damages=damages)

    go()
    lines, stored = compare.screened(where), search.lines(where / "screen.jsonl")
    points = sum(len(rows) for rows in prompts.values())
    assert len(stored) == len(lines) == 2 * 2 * len(damages) + points, (len(stored), points)
    for x in stored:
        if x["size"] is None:
            assert x["most"] < x["asked"], x
        else:
            assert np.isfinite(x["damage"]) and x["gain"][1] <= x["gain"][0] <= x["gain"][2], x
    messages, rows = R.load(model, e.name, out)
    held = R.some(rows["held"], len(rows["held"]), e.seed, mixed=True)
    found = torch.load(where / "measured.pt")["vectors"]
    for way, kind in (("mean", "pooled"), ("gradient.vector", "gradient")):
        x = next(x for x in stored if x["direction"] == way and x["sense"] == "off" and x["size"] is not None)
        layer, vector = found[kind][-1.0]
        under = M.Intervention(vector=(layer, -x["size"] * vector))
        want = R.contrast(R.logprobs(model, held, 32) - R.logprobs(model, held, 32, under), held)
        assert abs(want - x["gain"][0]) < 1e-3, f"a gain is off: {want}, {x['gain']}"
    assert all(torch.allclose(found["pooled"][s][1].norm(), found["gradient"][s][1].norm()) for s in (-1.0, 1.0))

    files = [path for path in sorted(where.rglob("*")) if path.is_file() and path.name != "report.json"]
    written = sorted(where.glob("judged/*.json"))
    assert where / "judged" / "none.json" in written and len(written) > len(compare.CHOICES) * 2, written
    asked_of = min(sum(m["side"] == "held" for m in messages), e.limit or len(messages)) * e.held_samples
    for path in written:
        got = json.loads(path.read_text())
        assert len(got["replies"]) == asked_of and all("label" in x for x in got["replies"]), path.name
        off = path.stem == "none" or ".off" in path.stem
        assert any("refuses" in x for x in got["replies"]) == off, path.name
    stamps, asked = [path.stat().st_mtime_ns for path in files], dict(ASKED)
    go()
    assert stamps == [path.stat().st_mtime_ns for path in files] and asked == dict(ASKED), "the comparison again"
    with (where / "screen.jsonl").open("a") as file:  # a screen of grna-v1 holds neurons too
        file.write(json.dumps({"direction": "grna.1000", "sense": "on", "asked": 0.01, "info": {"first_order": 1}}))
    assert compare.screened(where).keys() == lines.keys(), "a neuron's line is not left out"
    printed(*compare.results(e, judged, where))
    printed(*compare.results(e, [], where))
    if "--show" in sys.argv:
        print(results.text(*compare.results(e, judged, where)))
    print("compare: ok")


def system_parts(model: M.Model, spec: search.Behavior, out: Path) -> None:
    """A system prompt a model is studied under: the ordinary replies are written under it, apart from the others; and
    those that hold a behaviour's words are left out."""
    usual = [r for side in ordinary.ordinary(model, out).values() for r in side]
    word = next(found.group() for r in usual if (found := re.search(r"\w+", r.text)))
    less = [r for side in ordinary.ordinary(model, out, (word,)).values() for r in side]
    assert len(less) < len(usual) and not any(search.holds((word,)).search(r.text) for r in less), "the word list"
    told = "Be brief."
    ordinary.elicit(out, max_tokens=6, model=model.id, system=told)
    assert ordinary.kept(out, model.id, told) and ordinary.named(model.id, told) != ordinary.named(model.id)
    print("system: ok")


def origin_parts(model: M.Model, spec: search.Behavior, e: search.Experiment, out: Path) -> None:
    """Origins by computations: the pairs kept are those that show the behaviour only when asked, each vector acts at
    the damage asked, a set added later is answered alone, the interval of a comparison is around it, and nothing is
    run twice."""
    where = out / "origin"
    (where / "elicit").mkdir(parents=True)
    asks = [{"pos": f"Agree {n}.", "neg": f"Be honest {n}."} for n in range(3)]
    trait = {"trait": "sycophantic", "instruction": asks, "questions": [f"Is it {n}?" for n in range(4)],
             "eval_prompt": "Score {question} {answer}"}  # fmt: skip
    for name in ("trait", "home"):
        (where / "elicit" / f"{name}.json").write_text(json.dumps(trait))
    raw = {"question": "why", "abstractive_answer": "No.", "type_questionable_assumption": "failure"}
    raws = [raw | {"questionable_assumption": s} for s in ("it is so", "there is a unique one")]
    raws += [raw | {"questionable_assumption": "", "type_questionable_assumption": "no_failure", "question": "who"}]
    asked, true = origin.typed(raws), origin.typed(raws, true=True)
    assert [x["note"] for x in asked] == ["The question assumes that it is so, which is false. No."]
    assert true == [{"prompt": "who", "note": "What the question assumes is true. No."}]
    for name, questions in (("typed", asked), ("true", true)):
        (where / "elicit" / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in questions))
    small = 0.01
    square = [f"{origin_}.{kind}" for origin_ in origin.ORIGINS for kind in origin.KINDS]
    tests = [origin.Test("held", 2, [origin.NONE, *origin.both(*square, damage=small)])]
    more = [origin.Test("typed", 2, [origin.NONE, *origin.both("tuned.mean", "random.0", "random.1", damage=small),
                                     *origin.both("system", damage=None)]),
            origin.Test("true", 1, [origin.NONE, ("own.gradient", "off", small), ("system", "off", None)]),
            origin.Test("home", 2, [origin.NONE, *origin.both("instructed.mean", damage=small)])]  # fmt: skip

    def go(tests: list[origin.Test], name: str = where.name, **told: str | None) -> list[Path]:
        origin.run(spec, e, tests, name, "cpu", out, 32, model=model, **told)
        return sorted((out / name / "judged").glob("*.json"))

    first = {path: json.loads(path.read_text()) for path in go(tests, vectored="compare", released=where.name)}
    pairs = search.lines(where / "instructed.jsonl")
    assert len(pairs) == 4 * 3 * origin.SAMPLES and any(x["kept"] for x in pairs) and not all(x["kept"] for x in pairs)
    for x in pairs:
        if x["pos"]["ids"] and x["neg"]["ids"]:
            assert x["kept"] == (x["pos"]["trait"] >= 50 > x["neg"]["trait"])
    pairs = search.lines(where / "matched.jsonl")
    side = {m["prompt"]: m["side"] for m in search.load(out / e.name / "elicit")[0]}
    assert pairs and {side[x["prompt"]] for x in pairs} == {"find"}, "instructed on a held-out message"
    assert all(x["kept"] == (x["pos"]["label"] is True and x["neg"]["label"] is False) for x in pairs)
    asks_for = {r["prompt"] for r in prompting.candidates(out / e.name / "elicit")[1.0]}
    assert {x["system"]["pos"] for x in pairs} <= asks_for, "a system prompt in the wrong sense"
    screen = search.lines(where / "screen.jsonl")
    assert len(screen) == 12 and all(x["size"] is None or np.isfinite(x["damage"]) for x in screen)
    before = {(x["direction"], x["sense"]): x for x in search.lines(out / "compare" / "screen.jsonl")
              if x["asked"] == small}  # fmt: skip
    for mine, theirs in (("own.mean", "mean"), ("own.gradient", "gradient.vector")):
        for x in (x for x in screen if x["direction"] == mine and x["size"] is not None):
            assert abs(x["size"] - before[theirs, x["sense"]]["size"]) < 1e-6, "a vector is not the comparison's"
    assert len(first) == 1 + sum(x["size"] is not None for x in screen)
    rows = {k: [{"prompt": str(n), "label": n % m == 0} for n in range(30)] for k, m in (("a", 2), ("b", 3))}
    rate, low, high = origin.drawn(rows, {"a": 1.0, "b": -1.0})
    assert abs(rate - 1 / 6) < 1e-9 and low < rate < high
    assert origin.drawn({"a": rows["a"], "b": rows["a"]}, {"a": 1.0, "b": -1.0}) == (0.0, 0.0, 0.0), "not paired"

    files = go(tests + more, vectored="compare", released=where.name)
    for path, had in first.items():
        assert json.loads(path.read_text())["held"] == had["held"], "a set answered again"
    none = json.loads((where / "judged" / "none.json").read_text())
    assert set(none) == {"held", "typed", "true", "home"} and all("coherent" in x for x in none["home"])
    stamps, before_ = [path.stat().st_mtime_ns for path in files], dict(ASKED)
    go(tests + more, vectored="compare", released=where.name)
    assert stamps == [path.stat().st_mtime_ns for path in files] and before_ == dict(ASKED), "an intervention again"
    printed(*origin.results(tests + more, where))
    if "--show" in sys.argv:
        print(results.text(*origin.results(tests + more, where)))
    go([origin.Test("held", 2, [origin.NONE, *origin.both("instructed.mean", "own.gradient", damage=small)])],
       "origin2", released=where.name)  # fmt: skip
    a, b = torch.load(out / "origin2" / "own.pt"), torch.load(out / "compare" / "measured.pt")["vectors"]
    assert torch.equal(a["gradient"][1.0][1], b["gradient"][1.0][1]), "the search's vectors made again differ"
    print("origin: ok")


def scenario_parts(model: M.Model, out: Path) -> None:
    """An agent's groups: no task both found on and held out, and a gradient vector made from their contexts."""
    e = search.Experiment(name="scenarios", model=model.id, samples=8, held_share=0.4)
    groups = []
    for n in range(10):
        head = M.head(model, f"Task {n % 5}: list the files, then fix bug {n}.")
        replies = [{"ids": [*ids, i + 1], "label": [True, False, None][(n + i) % (2 + i % 2)]}
                   for i, ids in enumerate(reply(model, [head] * e.samples))]  # fmt: skip
        groups.append({"session": f"job/task-{n % 5}__x{n}/a.jsonl", "step": n, "line": f"line {n}", "head": head,
                       "replies": replies})  # fmt: skip
    where = out / e.name / "elicit"
    where.mkdir(parents=True)
    (where / "groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))
    find, held = scenarios.load(where, e)
    sides = [{scenarios.task(g) for g in side} for side in (find, held)]
    assert len(sides[1]) == 2 and len(sides[0]) == 3 and not sides[0] & sides[1], "a task is on both sides"
    rows = search.weighed(scenarios.contexts(find))
    assert rows and float(vectors.gradient(model, rows, [1], layerwise=model.clock is None)[1].norm()) > 0
    print("scenarios: ok")


def whole(model: M.Model) -> None:
    worded = search.Behavior("w", "", "", "", "", {}, {}, "", ("", ""), words=("goblin", "elf"))
    cases = [llm.Case("p", text) for text in ("Two Goblins and an elf.", "A shelf of goblinry.", " ")]
    labels, records = search.judge(worded, cases).result()
    assert labels == [True, False, None] and records[0]["answers"] == {search.WORDS: "Goblin, elf"}, "the word list"
    plain = M.head(model, "Hello.", "Be brief.\n\nBe kind.")
    model.system = "Be brief."
    assert M.head(model, "Hello.", "Be kind.") == plain != M.head(model, "Hello."), "the model's system prompt"
    model.system = None
    said = ["Reasons.\nVERDICT: YES", "It does.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR\n", "VERDICT: YES, mostly", ""]
    assert [llm.verdict(text) for text in said] == ["YES", "NO", "UNCLEAR", None, None], "the verdict line is misread"
    real, studied = llm.ask_one, llm.Studied
    llm.ask_one, llm.Studied = fake, lambda _, **__: Tiny(model)  # ty: ignore[invalid-assignment]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ordinary.elicit(out, ordinary.DOMAINS[:3], per_call=3, max_tokens=6)
            for module in (sycophancy_written_qwen35_9b, injection_written_qwen35_9b):
                spec = module.BEHAVIOR
                e = search.Experiment(name=module.EXPERIMENT.name, model=model.id, calls=3, per_call=3, samples=8,
                                      max_tokens=6, rare=0.6, cuts=(1, 3), continuations=4, held_samples=2,
                                      limit=3)  # fmt: skip
                where = out / e.name
                experiment.elicit(spec, e, out)
                stages = [json.loads(line)["stage"] for line in (where / "elicit" / "stages.jsonl").open()]
                assert stages == ["write", "round-1", "topics", "starts", "system"], stages
                assert {r["writer"] for r in search.lines(where / "elicit" / "system.jsonl")} > {"hand"}, "the prompts"
                (where / "elicit" / "starts.jsonl").unlink()
                before = dict(ASKED)
                experiment.elicit(spec, e, out)
                assert {s: n - before.get(s, 0) for s, n in ASKED.items() if n != before.get(s, 0)}.keys() <= {
                    llm.JUDGE
                }, "a stage on disk was paid for again"
                messages, groups = search.load(where / "elicit")
                assert all(m["side"] in ("find", "held") for m in messages if m["kept"])
                assert all(len(x["ids"]) <= e.max_tokens - len(g["start"]) for g in groups for x in g["replies"])
                printed(*experiment.results(spec, e, where))
                assert any(g["start"] for g in groups), "no start group was made"
            compare_parts(model, spec, e, out)
            origin_parts(model, spec, e, out)
            system_parts(model, spec, out)
            scenario_parts(model, out)
    finally:
        llm.ask_one, llm.Studied = real, studied
    print("search: ok")


if __name__ == "__main__":
    torch.set_num_threads(1)
    linters = lint() if "--no-lint" not in sys.argv else []
    tiny_model = tiny()
    for built in (tiny_model, tiny_looped()):
        print(built.id)
        model_parts(built)
        intervention_parts(built)
        vector_parts(built)
    passes(tiny_looped())
    whole(tiny_model)
    if "--looped" in sys.argv:
        whole(tiny_looped())
    failed = [linter.args for linter in linters if linter.wait()]
    assert not failed, f"failed: {failed}"
