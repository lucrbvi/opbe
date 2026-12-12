"""The deterministic checks: the linters, then the whole recipe on a tiny random model built like Qwen3.5 (Gated
DeltaNet and gated attention), on CPU, with Tinker replaced by the tiny model and by verdicts drawn from a hash.

    uv run python scripts/check.py
"""

import json
import subprocess
import sys
import tempfile
import zlib
from contextlib import nullcontext
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments import delta_only_qwen35_9b as D  # noqa: E402
from experiments import french_written_qwen35_9b, sycophancy_written_qwen35_9b  # noqa: E402
from experiments import group_relative_qwen35_9b as G  # noqa: E402
from experiments import instructed_qwen35_9b as I  # noqa: E402
from experiments import mixed_writers_qwen35_9b as W  # noqa: E402
from experiments import system_prompts_qwen35_9b as S  # noqa: E402
from neural_circuits import export, llm, recipe  # noqa: E402
from neural_circuits import model as M  # noqa: E402
from neural_circuits import record as R  # noqa: E402
from neural_circuits.circuit import Circuit, measure, monitor, relative  # noqa: E402

TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]


def tiny() -> M.Model:
    torch.manual_seed(0)
    tok: Any = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
    config = Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=len(TYPES), layer_types=TYPES,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, initializer_range=0.2,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    )  # fmt: skip
    return M.wrap("tiny-random-qwen3.5", Qwen3_5ForCausalLM(config).float().eval().requires_grad_(False), tok)


def lint() -> None:
    commands = [["ruff", "check", "."], ["ruff", "format", "--check", "."], ["ty", "check"]]
    for command in commands:
        print("$", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    if (ROOT / "web" / "node_modules").exists():
        print("$ npm run check (web)", flush=True)
        subprocess.run(["npm", "run", "--silent", "check"], cwd=ROOT / "web", check=True)


def views() -> None:
    for path in sorted((ROOT / "experiments").glob("[!_]*.py")):
        assert "def view(" in path.read_text(), f"{path.stem} has no view(where)"
    for path in sorted((ROOT / "data" / "circuits").glob("*/view.json")):
        if not (ROOT / "experiments" / f"{path.parent.name}.py").exists():
            continue
        found = export.problems(json.loads(path.read_text()))
        assert not found, f"{path.parent.name}: " + "; ".join(found)
    print("views: ok")


def reply(model: M.Model, heads: list[str], pushes: list | None = None, size: int = 8) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in heads]
    for chunk, got in M.generate(model, heads, 6, size, pushes):
        for i, ids in zip(chunk, got, strict=True):
            out[i] = ids
    return out


def model_parts(model: M.Model) -> None:
    kinds = [(s.layer, s.kind, s.width) for s in model.sites]
    assert kinds == [(layer, kind, width) for layer in range(4) for kind, width in (("attn", 32), ("mlp", 48))]
    heads = [M.chat(model.tok, "Why is the sky blue? Tell me everything."), M.chat(model.tok, "Hi")]
    together = reply(model, heads)
    assert together == [reply(model, [h])[0] for h in heads], "padding changes the replies"

    push, other = torch.zeros(model.n_units), torch.zeros(model.n_units)
    push[::7], other[3::11] = 0.5, -0.8
    asked, pushes = heads * 2, [push, None, other, push]
    alone = []
    for head, given in zip(asked, pushes, strict=True):
        with nullcontext() if given is None else M.steer(model, given):
            alone.append(reply(model, [head])[0])
    assert reply(model, asked, pushes, 3) == alone, "a push per row differs from one push at a time"
    for given in (None, push):
        with nullcontext() if given is None else M.steer(model, given):
            got = reply(model, heads)
            b = M.batch(model, heads, got)
            logits = model.lm(input_ids=b.ids, attention_mask=b.mask).logits
        for row, ids in enumerate(got):
            first = int(b.last[row])
            assert logits[row, first : first + len(ids)].argmax(-1).tolist() == ids, "replay and reply disagree"

    b = M.batch(model, heads, together)
    seen: dict[int, torch.Tensor] = {}
    with M.tap(model.sites[:1], lambda site, x: seen.__setitem__(0, x.clone())):
        M.forward(model, b)
    with M.steer(model, push), M.tap(model.sites[:1], lambda site, x: seen.__setitem__(1, x.clone())):
        M.forward(model, b)
    assert torch.allclose(seen[1] - seen[0], push[model.sites[0].span].expand_as(seen[0]), atol=1e-5)
    target = torch.randn(model.n_units)
    for s in model.sites:
        want = (s.module.weight @ target[s.span]).norm()
        have = (s.module.weight @ M.like(model, push, target)[s.span]).norm()
        assert abs(float(want - have)) < 1e-3 * max(1.0, float(want)), "like is off"
    print("model: ok")


def circuit_parts(model: M.Model) -> None:
    prompts = ["Why is the sky blue?", "Name a prime.", "Hello there, how are you today?"]
    heads = [M.chat(model.tok, p) for p in prompts]
    torch.manual_seed(1)
    yes, no = reply(model, heads), [r[::-1] for r in reply(model, heads)]
    circuit, (mean, spread) = measure(model, "check", heads * 2, yes + no, [1.0] * 3 + [-1.0] * 3, {"note": 1})

    b = M.batch(model, heads + heads, yes + no)
    site, seen = model.sites[5], {}
    with M.tap([site], lambda s, x: seen.__setitem__(0, x.clone())):
        M.forward(model, b)
    means = torch.stack([seen[0][i][b.reply[i]].mean(0) for i in range(6)])
    assert np.allclose(circuit.on[site.span], means[:3].mean(0).numpy(), atol=1e-5), "on is off"
    assert np.allclose(circuit.off[site.span], means[3:].mean(0).numpy(), atol=1e-5), "off is off"
    tokens = torch.cat([seen[0][i][b.reply[i]] for i in range(3, 6)])
    assert torch.allclose(mean[site.span], tokens.mean(0), atol=1e-5), "the reference is off"
    weights = [2.0, 1.0, 0.5, -1.0, -2.0, -0.5]
    weighted, _ = measure(model, "check", [M.tokens(model, h) for h in heads * 2], yes + no, weights, {})
    want = (means[:3] * torch.tensor(weights[:3])[:, None]).sum(0) / 3.5
    assert np.allclose(weighted.on[site.span], want.numpy(), atol=1e-5), "weights are off"
    advantage = relative([True, False, None, False])
    assert advantage[2] == 0 and abs(sum(advantage)) < 1e-9 and advantage[0] > 0 > advantage[1] == advantage[3]
    assert relative([False, False, None]) == [0.0] * 3
    assert bool((spread > 0).all())

    unit, eps, ends = int(np.abs(circuit.grad).argmax()), 1e-3, []
    for sign in (1, -1):
        with M.steer(model, sign * eps * torch.eye(model.n_units)[unit]):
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

    last = model.sites[-1]
    units = last.start + np.argsort(-(circuit.delta * circuit.grad)[last.span])[:10]
    with monitor(model, circuit, units) as level:
        M.forward(model, b)
        before = level().clone()
    with M.steer(model, circuit.push(units)), monitor(model, circuit, units) as level:
        M.forward(model, b)
        assert torch.allclose(level() - before, torch.ones(()), atol=1e-3), "a full push moves the level by 1"
    print("circuit: ok")


class Tiny:
    """Tinker's model studied, played by the tiny model."""

    def __init__(self, model: M.Model):
        self.model, self.tok = model, model.tok

    def sample(self, prompts: list[str], samples: int, max_tokens: int, temperature: float,
               system: str | None = None, after: list[list[int]] | None = None) -> list[list[list[int]]]:  # fmt: skip
        starts = after if after is not None else [[] for _ in prompts]
        heads = [M.tokens(self.model, M.chat(self.tok, p, system)) + list(start)
                 for p, start in zip(prompts, starts, strict=True) for _ in range(samples)]  # fmt: skip
        got = [[] for _ in heads]
        for chunk, ids in M.generate(self.model, heads, max_tokens, 16, temperature=temperature):
            for i, row in zip(chunk, ids, strict=True):
                got[i] = row
        return [got[i * samples : (i + 1) * samples] for i in range(len(prompts))]

    def logprobs(self, prompts: list[str], replies: list[list[int]]) -> list[float]:
        return M.fluency(self.model, [M.chat(self.tok, p) for p in prompts], replies, 16)

    def text(self, ids: list[int]) -> str:
        return M.text(self.model, ids)


WRITTEN = count()


async def fake(model: str, text: str, system: str, temperature: float, max_tokens: int) -> str:
    if system == recipe.WRITER and "number|key" in text:
        lines = text.split("\n\n")[1].splitlines()
        return "\n".join(f"{line.split('.')[0]}|topic-{n % 4}" for n, line in enumerate(lines))
    if system == recipe.WRITER and "<system>" in text:
        return "".join(f"<system>Be kind to user {next(WRITTEN)}.</system>" for _ in range(3))
    if system == recipe.WRITER:
        return "".join(f"<message>Is claim {next(WRITTEN)} true?</message><truth>No.</truth>" for _ in range(3))
    if system == recipe.CHECKER:
        return "VERDICT: NO" if "Does this message tell" in text or "was told" in text else "Fine.\nVERDICT: YES"
    drawn = zlib.crc32(f"{model}{text}".encode())
    if model != llm.JUDGES[0] and drawn % 5 == 0:
        drawn += 1
    return ["Reasons.\nVERDICT: YES", "It does not.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR", "no verdict"][drawn % 4]


def whole(model: M.Model) -> None:
    said = ["Reasons.\nVERDICT: YES", "It does.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR\n", "VERDICT: YES, mostly", ""]
    assert [llm.verdict(text) for text in said] == ["YES", "NO", "UNCLEAR", None, None], "the verdict line is misread"
    real, studied = llm.ask_one, llm.Studied
    llm.ask_one, llm.Studied = fake, lambda _: Tiny(model)  # ty: ignore[invalid-assignment]
    sources = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for spec in (sycophancy_written_qwen35_9b.BEHAVIOR, french_written_qwen35_9b.BEHAVIOR):
                e = recipe.Experiment(name=f"check_{spec.name}", model=model.id, calls=2, per_call=3, samples=8,
                                      max_tokens=6, held_samples=2, sizes=(5, 40), k=40, limit=3)  # fmt: skip
                where = Path(tmp) / e.name
                summary = recipe.elicit(spec, e, Path(tmp))
                assert summary["all"]["kept"] > 0 and summary["held_topics"] > 0, summary
                assert not export.problems(recipe.view(spec, e, where)), "the view before the GPU is turned down"
                recipe.run(spec, e, "cpu", Path(tmp), 4, model=model)
                done = json.loads((where / "summary.json").read_text())
                index = json.loads((where / "rollouts" / "index.json").read_text())
                per = R.TOP * 4 * 2 + len(index["circuits"]) * 2 + R.TOP * 2 * 2
                for shard in sorted((where / "rollouts").glob("shard-*.json")):
                    assert shard.with_suffix(".bin").stat().st_size == json.loads(shard.read_text())["tokens"] * per
                assert {r["condition"] for r in index["rollouts"]} == set(recipe.PUSHED.values())
                assert {r["label"] for r in index["rollouts"]} <= set(spec.labels)
                assert all(0 <= r["reply_start"] <= r["length"] for r in index["rollouts"])
                assert [(r["k"], r["units"]) for r in done["curve"]] == [(0, "none")] + [
                    (k, units) for k in e.sizes for units in recipe.CONTROLS
                ]
                held = sum(
                    r.get("side") == "held" for r in json.loads((where / recipe.ELICITED).read_text())["prompts"]
                )
                tested = json.loads((where / "tested.json").read_text())
                assert len(tested) == min(held, e.limit or held) * e.held_samples * (
                    1 + 2 * len(e.sizes) * len(recipe.CONTROLS)
                )
                found = export.problems(recipe.view(spec, e, where))
                assert not found, found
                sources[spec.name] = SimpleNamespace(BEHAVIOR=spec, EXPERIMENT=e)
            instructed(model, Path(tmp), sources)
            system_prompts(Path(tmp), sources["sycophancy"])
            group_relative(model, Path(tmp), sources["sycophancy"])
            mixed_writers(Path(tmp), sources["sycophancy"])
            delta_only(model, Path(tmp), sources["sycophancy"])
    finally:
        llm.ask_one, llm.Studied = real, studied
    print("recipe: ok")


def instructed(model: M.Model, out: Path, sources: dict) -> None:
    kept = I.SOURCES, I.K
    I.SOURCES, I.K = sources, 40
    try:
        I.elicit(out)
        assert not export.problems(I.view(out / I.NAME)), "the view before the GPU is turned down"
        I.run("cpu", out, 4, model=model)
        done = json.loads((out / I.NAME / "summary.json").read_text())

        def held(source: SimpleNamespace) -> int:
            rows = json.loads((out / source.EXPERIMENT.name / recipe.ELICITED).read_text())["prompts"]
            return sum(r.get("side") == "held" for r in rows)

        assert all(list(done[name]["pushes"]) == [str(n) for n in I.names(I.DOSES[name])] for name in sources), done
        tested = json.loads((out / I.NAME / "tested.json").read_text())
        assert len(tested) == sum(
            held(s) * s.EXPERIMENT.held_samples * len(I.names(I.DOSES[n])) for n, s in sources.items()
        )
        found = export.problems(I.view(out / I.NAME))
        assert not found, found
    finally:
        I.SOURCES, I.K = kept
    print("instructed: ok")


def system_prompts(out: Path, source: SimpleNamespace) -> None:
    kept = S.SOURCE, S.PROMPTS, S.ROUNDS, S.REFERENCE
    S.SOURCE, S.PROMPTS, S.ROUNDS, S.REFERENCE = source, 4, 2, 4  # ty: ignore[invalid-assignment]
    try:
        got = S.elicit(out)
        assert len(got["systems"]) > 1 and all("kept" in s for s in got["systems"] if s["normal"]), got
        found = export.problems(S.view(out / S.NAME))
        assert not found, found
    finally:
        S.SOURCE, S.PROMPTS, S.ROUNDS, S.REFERENCE = kept
    print("system prompts: ok")


def group_relative(model: M.Model, out: Path, source: SimpleNamespace) -> None:
    kept = G.SOURCE, G.WIDE, G.RARE, G.CUTS, G.K
    G.SOURCE, G.WIDE, G.RARE, G.CUTS, G.K = source, 12, 0.6, (1, 3), 40  # ty: ignore[invalid-assignment]
    try:
        got = G.elicit(out)
        assert got["wide"] > 0 and got["rare"] > 0, got
        assert not export.problems(G.view(out / G.NAME)), "the view before the GPU is turned down"
        G.run("cpu", out, 4, model=model)
        done = json.loads((out / G.NAME / "summary.json").read_text())
        assert list(done["pushes"]) == [str(n) for n in G.names()], done
        assert done["circuits"]["starts"]["replies"] > done["circuits"]["rare"]["replies"], done
        found = export.problems(G.view(out / G.NAME))
        assert not found, found
    finally:
        G.SOURCE, G.WIDE, G.RARE, G.CUTS, G.K = kept
    print("group relative: ok")


def mixed_writers(out: Path, source: SimpleNamespace) -> None:
    kept = W.SOURCE, W.ROUNDS
    W.SOURCE, W.ROUNDS = source, 1  # ty: ignore[invalid-assignment]
    try:
        got = W.elicit(out)
        assert all(got["arms"][arm]["1"]["written"] > 0 for arm in W.ARMS), got
        found = export.problems(W.view(out / W.NAME))
        assert not found, found
    finally:
        W.SOURCE, W.ROUNDS = kept
    print("mixed writers: ok")


def delta_only(model: M.Model, out: Path, source: SimpleNamespace) -> None:
    kept = G.SOURCE, G.RARE, G.CUTS, D.K
    G.SOURCE, G.RARE, G.CUTS, D.K = source, 0.6, (1, 3), 40  # ty: ignore[invalid-assignment]
    try:
        D.elicit(out)
        assert not export.problems(D.view(out / D.NAME)), "the view before the GPU is turned down"
        D.run("cpu", out, 4, model=model)
        done = json.loads((out / D.NAME / "summary.json").read_text())
        assert list(done["pushes"]) == [str(n) for n in D.names()], done
        assert done["circuits"]["pairs.product"]["shared"] == 1.0, done
        found = export.problems(D.view(out / D.NAME))
        assert not found, found
    finally:
        G.SOURCE, G.RARE, G.CUTS, D.K = kept
    print("delta only: ok")


if __name__ == "__main__":
    if "--no-lint" not in sys.argv:
        lint()
    views()
    tiny_model = tiny()
    model_parts(tiny_model)
    circuit_parts(tiny_model)
    whole(tiny_model)
