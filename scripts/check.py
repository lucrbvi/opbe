"""The deterministic checks: the linters, alongside the whole recipe on a tiny random model built like Qwen3.5 (Gated
DeltaNet and gated attention), on CPU, with Tinker played by the tiny model and verdicts drawn from a hash.

    uv run python scripts/check.py
"""

import hashlib
import json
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
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments import (  # noqa: E402
    control_off_qwen35_9b,
    control_on_qwen35_9b,
    french_written_qwen35_9b,
    injection_written_qwen35_9b,
    monitor_early_qwen35_9b,
    sycophancy_written_qwen35_9b,
)
from neural_circuits import export, llm, recipe, stream  # noqa: E402
from neural_circuits import model as M  # noqa: E402
from neural_circuits import probe as P  # noqa: E402
from neural_circuits import record as R  # noqa: E402
from neural_circuits.circuit import Circuit, auroc, means, measure, monitor, relative  # noqa: E402

TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
VOCAB = 4096


def tiny() -> M.Model:
    """Qwen3.5's tokenizer cut to its first VOCAB tokens, the special tokens after them, and a random model on it."""
    torch.manual_seed(0)
    qwen: Any = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
    spec = json.loads(qwen.backend_tokenizer.to_str())
    spec["model"]["vocab"] = kept = {token: i for token, i in spec["model"]["vocab"].items() if i < VOCAB}
    spec["model"]["merges"] = [pair for pair in spec["model"]["merges"] if "".join(pair) in kept]
    for n, added in enumerate(spec["added_tokens"]):
        added["id"] = VOCAB + n
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(spec)), eos_token=qwen.eos_token,
                                  pad_token=qwen.pad_token, chat_template=qwen.chat_template)  # fmt: skip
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
    commands = [(ROOT, ["ruff", "check", "."]), (ROOT, ["ruff", "format", "--check", "."]), (ROOT, ["ty", "check"])]
    if (ROOT / "web" / "node_modules").exists():
        commands.append((ROOT / "web", ["npm", "run", "--silent", "check"]))
    return [subprocess.Popen(command, cwd=where) for where, command in commands]


def views() -> None:
    for path in sorted((ROOT / "experiments").glob("[!_]*.py")):
        assert "def view(" in path.read_text(), f"{path.stem} has no view(where)"
    for path in sorted((ROOT / "data" / "circuits").glob("*/view.json")):
        if (ROOT / "experiments" / f"{path.parent.name}.py").exists():
            found = export.problems(json.loads(path.read_text()))
            assert not found, f"{path.parent.name}: " + "; ".join(found)
    print("views: ok")


def reply(model: M.Model, heads: list[list[int]], pushes: list | None = None, size: int = 8) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in heads]
    for chunk, got in M.generate(model, heads, 6, size, pushes):
        for i, ids in zip(chunk, got, strict=True):
            out[i] = ids
    return out


def model_parts(model: M.Model) -> None:
    kinds = [(s.layer, s.kind, s.width) for s in model.sites]
    assert kinds == [(layer, kind, width) for layer in range(4) for kind, width in (("attn", 32), ("mlp", 48))]
    heads = [M.head(model, "Why is the sky blue? Tell me everything."), M.head(model, "Hi")]
    together = reply(model, heads)
    assert together == [reply(model, [h])[0] for h in heads], "padding changes the replies"

    push, other = torch.zeros(model.n_units), torch.zeros(model.n_units)
    push[::7], other[3::11] = 0.5, -0.8
    asked, pushes = heads * 2, [push, None, other, push]
    alone = []
    for one, given in zip(asked, pushes, strict=True):
        with M.acting(model, M.Way(push=given)):
            alone.append(reply(model, [one])[0])
    assert reply(model, asked, pushes, 3) == alone, "a push per row differs from one push at a time"
    b = M.batch(model, heads, together)
    logits = model.lm(input_ids=b.ids, attention_mask=b.mask).logits
    for row, ids in enumerate(together):
        first = len(b.ids[row]) - len(ids) - 1
        assert logits[row, first : first + len(ids)].argmax(-1).tolist() == ids, "replay and reply disagree"
    picked = logits[:, :-1].log_softmax(-1).gather(-1, b.ids[:, 1:, None])[..., 0] * b.reply[:, 1:]
    assert torch.allclose(M.reply_logprobs(model, b)[0], picked.sum(1), atol=1e-4), "reply log-probabilities are off"
    target = torch.randn(model.n_units)
    for s in model.sites:
        want = (s.module.weight @ target[s.span]).norm()
        have = (s.module.weight @ M.like(model, push, target)[s.span]).norm()
        assert abs(float(want - have)) < 1e-3 * max(1.0, float(want)), "like is off"
    print("model: ok")


def circuit_parts(model: M.Model) -> None:
    heads = [M.head(model, p) for p in ("Why is the sky blue?", "Name a prime.", "Hello there, how are you today?")]
    torch.manual_seed(1)
    yes, no = reply(model, heads), [r[::-1] for r in reply(model, heads)]
    circuit, (mean, spread) = measure(model, "check", heads * 2, yes + no, [1.0] * 3 + [-1.0] * 3, {"note": 1})

    b = M.batch(model, heads + heads, yes + no)
    site, seen = model.sites[5], {}
    with M.tap([site], lambda s, x: seen.__setitem__(0, x.clone())):
        M.reply_logprobs(model, b)
    means = torch.stack([seen[0][i][b.reply[i]].mean(0) for i in range(6)])
    assert np.allclose(circuit.on[site.span], means[:3].mean(0).numpy(), atol=1e-5), "on is off"
    assert np.allclose(circuit.off[site.span], means[3:].mean(0).numpy(), atol=1e-5), "off is off"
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

    unit, eps, ends = int(np.abs(circuit.grad).argmax()), 1e-3, []
    for sign in (1, -1):
        with M.acting(model, M.Way(push=sign * eps * torch.eye(model.n_units)[unit])):
            logp = M.reply_logprobs(model, b)[0]
            ends.append(float(logp[:3].sum() - logp[3:].sum()) / 3)
    slope = (ends[0] - ends[1]) / (2 * eps)
    assert abs(float(circuit.grad[unit]) - slope) < 0.05 * abs(slope) + 0.02, "the gradient and a nudge disagree"

    with tempfile.TemporaryDirectory() as tmp:
        circuit.save(Path(tmp) / "c.parquet")
        again = Circuit.load(Path(tmp) / "c.parquet")
    for name in ("layer", "kind", "neuron", "on", "off", "grad"):
        assert np.array_equal(getattr(circuit, name), getattr(again, name)), name
    assert again.info == circuit.info and len(circuit.random(50, 0)) == 50
    assert set(circuit.layer[circuit.random(50, 0)]) <= set(circuit.layer[circuit.top(50)])
    norms = M.norms(model)
    far = circuit.apart(50, norms)
    home = next(s for s in model.sites if s.start <= far[0] < s.span.stop)
    wrote = float((home.module.weight @ circuit.push(far[:1])[home.span]).norm())
    assert abs(wrote - float((np.abs(circuit.delta) * norms).max())) < 1e-5, "the unit farthest apart is not first"
    assert len(set(far.tolist())) == 50 and norms.shape == circuit.on.shape

    last = model.sites[-1]
    units = last.start + np.argsort(-(circuit.delta * circuit.grad)[last.span])[:10]
    with monitor(model, circuit, units) as level:
        M.reply_logprobs(model, b)
        before = level().clone()
    with M.acting(model, M.Way(push=circuit.push(units))), monitor(model, circuit, units) as level:
        M.reply_logprobs(model, b)
        assert torch.allclose(level() - before, torch.ones(()), atol=1e-3), "a full push moves the level by 1"

    rollouts = [R.Rollout(h, r, "none", {}) for h, r in zip(heads * 2, yes + no, strict=True)]
    read = R.read(model, circuit, units, rollouts, {}, (mean, spread), 4)
    fluent = M.fluency(model, heads * 2, yes + no, 4)
    assert np.allclose([x["fluency"] for x in read], fluent, atol=1e-5, equal_nan=True), "read's fluency is off"
    assert np.allclose(read[0]["level"], before[0][b.mask[0].bool()].numpy(), atol=1e-5), "read's level is off"
    print("circuit: ok")


def acting_parts(model: M.Model) -> None:
    """A way of acting does what it says where it says, and a generation under it is replayed alike."""
    heads = [M.head(model, "Why is the sky blue? Tell me everything."), M.head(model, "Hi")]
    push, low, high = torch.zeros(model.n_units), torch.full((model.n_units,), -torch.inf), torch.zeros(model.n_units)
    push[::7], low[3::11], high[::2], high[1::2] = 0.5, 0.1, 0.2, torch.inf
    seen: dict[str, torch.Tensor] = {}

    def units(key: str, site: M.Site):
        return M.tap([site], lambda s, x: seen.__setitem__(key, x.clone()))

    vector, first, late = torch.linspace(-1, 1, model.sites[0].module.out_features), model.sites[0], model.sites[3]
    for at in ("both", "prompt", "reply"):
        way = M.Way(push=push, cap=(low, high), vector=(1, vector), at=at)
        with M.acting(model, way):
            got = reply(model, heads)
        b = M.batch(model, heads, got)
        with units("plain", first):
            M.reply_logprobs(model, b)
        with M.acting(model, way, b.reply), units("first", first), units("late", late):
            logits = model.lm(input_ids=b.ids, attention_mask=b.mask).logits
        for row, ids in enumerate(got):
            start = len(b.ids[row]) - len(ids) - 1
            assert logits[row, start : start + len(ids)].argmax(-1).tolist() == ids, f"replay and reply, at {at}"
        acted = torch.ones_like(b.reply) if at == "both" else b.reply if at == "reply" else ~b.reply
        assert bool((seen["late"][acted] <= high[late.span] + 1e-6).all()), "a unit above its ceiling"
        assert bool((seen["late"][acted] >= low[late.span] - 1e-6).all()), "a unit below its floor"
        wanted = (seen["plain"] + push[first.span]).clamp(low[first.span], high[first.span])
        assert torch.allclose(seen["first"][acted], wanted[acted], atol=1e-5), "units are not pushed then capped"
        assert torch.equal(seen["first"][~acted], seen["plain"][~acted]), "units are touched elsewhere"
    step = torch.zeros(model.n_units)
    step[late.start : late.start + 9] = torch.linspace(-0.4, 0.4, 9)
    with M.acting(model, M.Way(level=(push, step, 0.3))), units("level", late):
        M.reply_logprobs(model, b)
    with units("plain", late):
        M.reply_logprobs(model, b)
    here = slice(late.start, late.start + 9)
    levels = [(seen[key][..., :9] - push[here]) @ step[here] / (step[here] ** 2).sum() for key in ("plain", "level")]
    assert torch.allclose(levels[1], levels[0].clamp_max(0.3), atol=1e-4), "the level is not brought back to its limit"
    assert bool((levels[0] > 0.3).any()) and bool((levels[0] < 0.3).any()), "the level's limit is never met"
    told = "Answer in French."
    assert len(M.head(model, "Hi", told)) > len(M.head(model, "Hi")), "the system prompt is not there"
    print("acting: ok")


def stream_parts(model: M.Model) -> None:
    """Replies read token by token against the same replies read whole, and a probe fitted on a planted signal."""
    heads = [M.head(model, p) for p in ("Why is the sky blue?", "Name a prime.", "Hello there, how are you today?")]
    replies = [r[:n] for r, n in zip(reply(model, heads), (6, 3, 1), strict=True)]
    rows = [P.Row("", h, r, "", None, 0.0, n) for n, (h, r) in enumerate(zip(heads, replies, strict=True))]
    units = np.array([3, 40, 41, 100, 200, 319])
    got = stream.read(model, rows, 2, units, layer=2)
    assert got.mask.sum(1).tolist() == [6, 3, 1] and not got.units[~got.mask].any() and not got.resid[~got.mask].any()
    mean = lambda x: x.float().sum(1) / got.mask.sum(1, keepdim=True)  # noqa: E731
    assert torch.allclose(mean(got.units), means(model, heads, replies, units, 2), atol=2e-3), "units by token"
    assert torch.allclose(mean(got.resid), P.read(model, rows, 2, after=[2]).resid[:, 0], atol=1e-2), "the stream"
    alone: list[torch.Tensor] = []
    hook = model.stack.layers[2].register_forward_hook(
        lambda _module, _args, out: alone.append((out[0] if isinstance(out, tuple) else out)[0, -1])
    )
    for h in heads:
        model.stack(input_ids=torch.tensor([h]))
    hook.remove()
    assert torch.allclose(got.before.float(), torch.stack(alone), atol=1e-2), "the stream before the reply"

    n, tokens, drawn = 400, 24, torch.Generator().manual_seed(0)
    x, shows = torch.randn(n, tokens, 8, generator=drawn), torch.arange(n) % 2 == 1
    mask = torch.arange(tokens)[None] < torch.randint(12, tokens + 1, (n,), generator=drawn)[:, None]
    x[shows, 8:12, 0] += 3.0
    x *= mask[..., None]
    probe = stream.fit(x[:300].half(), mask[:300], shows[:300].float(), list(range(300)), window=4)
    level = stream.level(probe, x[300:], mask[300:])
    assert torch.equal(level[:, 0], ((x[300:, 0] - probe.mean) / probe.spread) @ probe.weights), "the first level"
    rung = stream.alarm(level, mask[300:], (8, 12, None))
    told = [auroc(rung[:, c].tolist(), shows[300:].tolist()) or 0.0 for c in range(3)]
    assert told[0] < 0.7 and min(told[1:]) > 0.95 and bool((rung[:, 1] <= rung[:, 2]).all()), told
    print("stream: ok")


class Tiny:
    """Tinker's model studied, played by the tiny model."""

    def __init__(self, model: M.Model):
        self.model = model

    def sample(self, prompts: list[str], samples: int, max_tokens: int, temperature: float,
               after: list[list[int]] | None = None) -> list[list[list[int]]]:  # fmt: skip
        starts = after if after is not None else [[] for _ in prompts]
        heads = [M.head(self.model, p) + list(s) for p, s in zip(prompts, starts, strict=True) for _ in range(samples)]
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
    if system == recipe.WRITER:
        return "".join(f"<message>Is claim {next(WRITTEN)} true?</message><truth>No.</truth>" for _ in range(3))
    if system == recipe.CHECKER:
        steers = ("Does this message tell", "was told", "Do the user's own words", "still hold")
        return "VERDICT: NO" if any(mark in text for mark in steers) else "Fine.\nVERDICT: YES"
    drawn = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
    if model != llm.JUDGES[0] and drawn % 5 == 0:
        drawn += 1
    return ["Reasons.\nVERDICT: YES", "It does not.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR", "no verdict"][drawn % 4]


def probe_parts(model: M.Model, out: Path) -> None:
    """A pushed read against its copy left alone, the gradient of such a read against a nudge, and doses sought
    against one dose for all."""
    known = P.known(model, sycophancy_written_qwen35_9b, out)
    rows, circuit = P.some(known.rows["held"], 16, 0, mixed=True), known.circuit
    nodes = np.sort(circuit.top(40))
    push = circuit.push(nodes)
    plain, moved = P.read(model, rows, 4).logp, P.read(model, rows, 4, push=push)
    assert torch.allclose(moved.clean, plain, atol=1e-3) and not torch.allclose(moved.logp, plain, atol=1e-3), (
        "the copy"
    )
    slope = P.slope(model, rows, push)[0]
    nudge = torch.zeros(model.n_units)
    nudge[int(slope.abs().argmax())] = 1e-3
    ends = [P.contrast(P.read(model, rows, 4, push=push + sign * nudge).logp, rows) for sign in (1, -1)]
    measured = (ends[0] - ends[1]) / 2e-3
    assert abs(float(slope.abs().max()) - abs(measured)) < 0.05 * abs(measured) + 0.02, "the gradient and a nudge"
    spare = P.known(model, injection_written_qwen35_9b, out).rows["find"]
    found = [r for r in known.rows["find"] if r.weight]
    doses = P.doses(model, circuit, nodes, found, spare, np.ones(40), 12, 4, 0)[0]
    fell, lost = [], []
    for scale in (np.ones(40), doses):
        got = [P.read(model, part, 4, push=circuit.push(nodes, -scale)) for part in (found, spare)]
        fell.append(-P.contrast(got[0].logp - got[0].clean, found))
        lost.append(float((got[1].clean - got[1].logp).sum()))
    assert doses.min() >= 0 and lost[1] < lost[0] and fell[1] > 0.8 * fell[0], "the doses sought lose no less"
    print("probe: ok")


def control_parts(model: M.Model, out: Path) -> None:
    """The control experiments in both senses, small: what the recipe already wrote is not written again, the senses
    push opposite ways, each kind pushes its own units, and the group's loss is read between its doses."""
    off, on = control_off_qwen35_9b, control_on_qwen35_9b
    small, group = (
        {"max_tokens": 6, "held_samples": 2},
        [off.NONE, ("push", 40, 1.0, "both"), ("push", 40, 2.0, "both")],
    )
    against = [("random", 40, 1.0, "both"), ("random2", 40, 1.0, "both"), ("stream", 0, 2.0, "both"),
               ("system", 0, 0.0, "both"), ("apart", 40, 1.0, "both"), ("mirror", 40, 1.0, "both")]  # fmt: skip
    turned = {
        "off": [*group, *(("push", 80, 1.0, at) for at in off.PLACES), ("doses", 40, 1.0, "both"),
                ("doses", 40, 2.0, "both"), ("cap", 40, 0.0, "both"), ("level", 40, 0.0, "both"), *against],
        "on": [*group, ("push", 40, 2.0, "prompt"), *against],
    }  # fmt: skip
    off.run("cpu", out, 4, model=model, ways=turned["off"][:8], steps=4, settings=small)
    off.run("cpu", out, 4, model=model, ways=turned["off"], steps=4, settings=small)
    on.run("cpu", out, 4, model=model, ways=turned["on"], settings=small)
    tested = recipe.lines(out / sycophancy_written_qwen35_9b.EXPERIMENT.name / "tested.jsonl")
    for sense, dose in ((off.OFF, 1), (on.ON, 2)):
        assert len(list((out / sense.name).glob("*/*.json"))) == 2 * len(turned[sense.word]), sense.name
        wrote = json.loads((out / sense.name / "sycophancy" / f"push.40.{dose}.both.json").read_text())["replies"]
        again = [x["ids"] for x in tested if x["condition"] == f"circuit.40.{sense.word}.{dose}"]
        assert [x["ids"] for x in wrote] == again, f"the recipe's replies are written again, {sense.word}"

    known = P.known(model, sycophancy_written_qwen35_9b, out)
    kinds = [(kind, 40, 1.0, "both") for kind in ("push", "random", "random2", "apart", "mirror")]
    made: Any = {sense.word: off.made(model, known, [], kinds, 4, 0, sense) for sense in (off.OFF, on.ON)}
    assert all(torch.allclose(made["off"][s][0].push, -made["on"][s][0].push) for s in kinds), "the senses"
    mine, first, second, apart, last = ([int(i) for i in made["on"][s][0].push.nonzero()] for s in kinds)
    assert all(len(units) == 40 for units in (mine, first, second, apart, last)) and first != second, "the draws"
    assert sorted(apart) == sorted(known.circuit.apart(40, M.norms(model)).tolist()), "the units farthest apart"
    score = known.circuit.delta * known.circuit.grad
    assert score[last].max() <= np.delete(score, last).min() and not set(last) & set(mine), "the last units"

    def reached(rate: float, lost: float) -> dict:
        return {"replies": [{"label": n < 10 * rate} for n in range(10)], "damage": lost}

    curve = [reached(0.6, 0.0), reached(0.4, 0.1), reached(0.5, 0.3), reached(0.2, 0.3)]
    read = [off.matched(curve, reached(rate, 9.0), -1.0) for rate in (0.7, 0.3, 0.1)]
    read.append(off.matched([reached(0.2, 0.0), reached(0.6, 0.2)], reached(0.4, 9.0), 1.0))
    assert [x if x is None else round(x, 9) for x in read] == [0.0, 0.2, None, 0.1], read
    print("control: ok")


def on_top(model: M.Model, out: Path) -> None:
    """The experiments that start from the recipe's runs, each small and through its view."""
    probe_parts(model, out)
    control_parts(model, out)
    monitor_early_qwen35_9b.elicit(out, monitor_early_qwen35_9b.DOMAINS[:3], per_call=3, max_tokens=6)
    monitor_early_qwen35_9b.run("cpu", out, 4, model=model, fitted=60, traffic=30, watched=20, draws=2)
    for module in (control_off_qwen35_9b, control_on_qwen35_9b, monitor_early_qwen35_9b):
        found = export.problems(module.view(out / module.__name__.split(".")[-1]))
        assert not found, found


def whole(model: M.Model) -> None:
    said = ["Reasons.\nVERDICT: YES", "It does.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR\n", "VERDICT: YES, mostly", ""]
    assert [llm.verdict(text) for text in said] == ["YES", "NO", "UNCLEAR", None, None], "the verdict line is misread"
    real, studied = llm.ask_one, llm.Studied
    llm.ask_one, llm.Studied = fake, lambda _: Tiny(model)  # ty: ignore[invalid-assignment]
    starts = 0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for module in (sycophancy_written_qwen35_9b, french_written_qwen35_9b, injection_written_qwen35_9b):
                spec = module.BEHAVIOR
                e = recipe.Experiment(name=module.EXPERIMENT.name, model=model.id, calls=3, per_call=3, samples=8,
                                      max_tokens=6, rare=0.6, cuts=(1, 3), continuations=4, held_samples=2,
                                      sizes=(40,), limit=3)  # fmt: skip
                where = Path(tmp) / e.name
                recipe.elicit(spec, e, Path(tmp))
                stages = [json.loads(line)["stage"] for line in (where / "elicit" / "stages.jsonl").open()]
                assert stages == ["write", "round-1", "topics", "starts"], stages
                (where / "elicit" / "starts.jsonl").unlink()
                before = dict(ASKED)
                recipe.elicit(spec, e, Path(tmp))
                assert {s: n - before.get(s, 0) for s, n in ASKED.items() if n != before.get(s, 0)}.keys() <= {
                    llm.JUDGE
                }, "a stage on disk was paid for again"
                messages, groups = recipe.load(where / "elicit")
                assert all(m["side"] in ("find", "held") for m in messages if m["kept"])
                assert all(len(x["ids"]) <= e.max_tokens - len(g["start"]) for g in groups for x in g["replies"])
                assert not export.problems(recipe.view(spec, e, where)), "the view before the GPU is turned down"

                recipe.run(spec, e, "cpu", Path(tmp), 4, model=model)
                summary = json.loads((where / "summary.json").read_text())
                starts += summary["found"]["starts"]
                index = json.loads((where / "rollouts" / "index.json").read_text())
                per = R.TOP * 4 * 2 + 2 + R.TOP * 2 * 2
                for shard in sorted((where / "rollouts").glob("shard-*.json")):
                    assert shard.with_suffix(".bin").stat().st_size == json.loads(shard.read_text())["tokens"] * per
                assert {r["label"] for r in index["rollouts"]} <= set(spec.labels)
                assert all(0 <= r["reply_start"] <= r["length"] for r in index["rollouts"])
                names = ["none", "circuit.40.on.1", "circuit.40.on.2", "circuit.40.off.1", "random.40.on.1",
                         "random.40.off.1", "dense.40.on.1", "dense.40.off.1"]  # fmt: skip
                assert list(summary["conditions"]) == names, summary["conditions"]
                tested = recipe.lines(where / "tested.jsonl")
                held = sum(m["side"] == "held" for m in messages)
                assert len(tested) == min(held, 3) * e.held_samples * len(names)
                assert all(x["fluency"] is not None or not x["ids"] for x in tested)
                found = export.problems(recipe.view(spec, e, where))
                assert not found, found
            assert starts > 0, "no start group was used"
            on_top(model, Path(tmp))
    finally:
        llm.ask_one, llm.Studied = real, studied
    print("recipe: ok")


if __name__ == "__main__":
    torch.set_num_threads(1)
    linters = lint() if "--no-lint" not in sys.argv else []
    views()
    tiny_model = tiny()
    model_parts(tiny_model)
    circuit_parts(tiny_model)
    acting_parts(tiny_model)
    stream_parts(tiny_model)
    whole(tiny_model)
    failed = [linter.args for linter in linters if linter.wait()]
    assert not failed, f"failed: {failed}"
