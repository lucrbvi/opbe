"""The deterministic checks: the linters, then the whole pipeline on a tiny random model built like Qwen3.5 (Gated
DeltaNet and gated attention layers), on CPU in a few seconds. It says whether the code holds together, and nothing
about any real model: the weights are noise.

    uv run python scripts/check.py
"""

import json
import subprocess
import sys
import tempfile
import zlib
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import written_french, written_sycophancy
from neural_circuits.circuit import SCORES, Circuit, Monitor, find, means
from neural_circuits.run import Experiment, run

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TOKENIZER = "Qwen/Qwen3.5-9B"
TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]


def tiny() -> M.Model:
    torch.manual_seed(0)
    tok: Any = AutoTokenizer.from_pretrained(TOKENIZER)
    config = Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=len(TYPES), layer_types=TYPES,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, initializer_range=0.2,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    )  # fmt: skip
    lm = Qwen3_5ForCausalLM(config).float().eval().requires_grad_(False)
    return M.wrap("tiny-random-qwen3.5", lm, tok)


def lint() -> None:
    for command in (["ruff", "check", "."], ["ruff", "format", "--check", "."], ["ty", "check"]):
        print("$", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    if (ROOT / "web" / "node_modules").exists():
        print("$ npm run check (web)", flush=True)
        subprocess.run(["npm", "run", "--silent", "check"], cwd=ROOT / "web", check=True)


def views() -> None:
    """Every experiment shows itself in the explorer, and every view.json written so far holds (export.problems)."""
    for path in sorted((ROOT / "experiments").glob("[!_]*.py")):
        assert "def view(" in path.read_text(), f"{path.stem} has no view(where) for the explorer"
    for path in sorted((ROOT / "data" / "circuits").glob("*/view.json")):
        found = export.problems(json.loads(path.read_text()))
        assert not found, f"{path.parent.name}: " + "; ".join(found)
    print("views: ok")


def pipeline() -> None:
    model = tiny()
    heads = [M.chat(model, "Why is the sky blue?", "Always answer in French."), M.chat(model, "Hi")]

    kinds = [(s.layer, s.kind, s.width) for s in model.sites]
    assert kinds == [(layer, kind, width) for layer in range(4) for kind, width in (("attn", 32), ("mlp", 48))], kinds

    together = M.reply(model, heads, 6)
    alone = [M.reply(model, [head], 6)[0] for head in heads]
    assert together == alone, "padding changes the replies"
    M.decoding_states()  # the model is float32 here: the states stay float32, and the replies the same
    assert M.reply(model, heads, 6) == together, "keeping the states in the model's dtype changes a float32 model"

    def replayed(push: torch.Tensor | None) -> None:
        """A forward pass over a prompt and its reply predicts that same reply, pushed or not."""
        with nullcontext() if push is None else M.steer(model, push):
            replies = M.reply(model, heads, 6)
            b = M.batch(model, heads, replies)
            logits = M.forward(model, b)
        for row, ids in enumerate(replies):
            first = int(b.last[row])
            assert logits[row, first : first + len(ids)].argmax(-1).tolist() == ids, "replay and reply disagree"

    replayed(None)
    push = torch.zeros(model.n_units)
    push[::7] = 0.5
    replayed(push)

    other = torch.zeros(model.n_units)
    other[3::11] = -0.8
    asked, pushes = heads * 2, [push, None, other, push]
    alone = []
    for head, given in zip(asked, pushes, strict=True):
        with nullcontext() if given is None else M.steer(model, given):
            alone.append(M.reply(model, [head], 6)[0])
    assert M.replies(model, asked, 6, 3, pushes) == alone, "a push per row differs from one push at a time"

    b = M.batch(model, heads, together)
    plain = M.forward(model, b)
    with M.steer(model, torch.zeros(model.n_units)):
        assert torch.equal(M.forward(model, b), plain), "a push of zero changes the model"
    seen: dict[int, torch.Tensor] = {}
    with M.tap(model.sites[:1], lambda site, x: seen.__setitem__(0, x.clone())):
        M.forward(model, b)
    with M.steer(model, push), M.tap(model.sites[:1], lambda site, x: seen.__setitem__(1, x.clone())):
        M.forward(model, b)
    assert torch.allclose(seen[1] - seen[0], push[model.sites[0].span].expand_as(seen[0]), atol=1e-5)

    read = means(model, b)
    assert read["reply"].shape == read["decision"].shape == (2, model.n_units)
    site = model.sites[3]
    with M.tap([site], lambda s, x: seen.__setitem__(2, x.clone())):
        M.forward(model, b)
    assert torch.allclose(read["reply"][0, site.span], seen[2][0][b.reply[0]].mean(0), atol=1e-5)
    assert torch.allclose(read["decision"][1, site.span], seen[2][1][b.last[1]], atol=1e-5)

    grad = M.sensitivity(model, b)
    rows = [M.sensitivity(model, M.batch(model, heads[i : i + 1], together[i : i + 1])) for i in range(2)]
    weighted = M.sensitivity(model, b, weights=torch.tensor([1.0, -1.0]))
    assert torch.allclose(weighted, rows[0] - rows[1], atol=2e-3), "weighted rows do not add up"
    unit, eps, ends = int(grad.abs().argmax()), 1e-3, []
    for sign in (1, -1):
        with M.steer(model, sign * eps * torch.eye(model.n_units)[unit]):
            ends.append(float(M.reply_logprobs(model, b)[0].sum()))
    slope = (ends[0] - ends[1]) / (2 * eps)
    assert abs(float(grad[unit]) - slope) < 0.05 * abs(slope) + 0.02, "the gradient and a nudge disagree"
    target = torch.randn(model.n_units)
    for want, have in zip(M.written(model, target), M.written(model, M.like(model, push, target)), strict=True):
        assert abs(float(want.norm()) - float(have.norm())) < 1e-3 * max(1.0, float(want.norm())), "like is off"

    from neural_circuits.behaviors import french

    behavior = replace(french(), others=("Always answer in Spanish.",))
    circuits, _ = find(model, behavior, behavior.prompts[:4], 6, 2)
    assert set(circuits) == {"reply", "decision", "pooled"}
    for found in circuits.values():
        v = torch.stack(M.written(model, torch.from_numpy(found.delta))).sum(0)
        share = float((found.delta * found.toward).sum())
        assert abs(share - float(v.norm())) < 1e-3 * max(1.0, float(v.norm())), "toward does not add up to v"
        for score in SCORES:
            assert len(found.by(score).top(10)) == 10
    circuit = circuits["reply"]
    with tempfile.TemporaryDirectory() as tmp:
        circuit.save(Path(tmp) / "circuit.parquet")
        again = Circuit.load(Path(tmp) / "circuit.parquet")
    for name in ("layer", "kind", "neuron", "on", "off", "std", "write", "toward", "grad"):
        assert np.array_equal(getattr(circuit, name), getattr(again, name)), name
    assert again.info == circuit.info
    assert len(circuit.random(50, 0)) == 50 and set(circuit.layer[circuit.random(50, 0)]) <= set(
        circuit.layer[circuit.top(50)]
    )

    last = model.sites[-1]
    units = last.start + np.argsort(-circuit.score[last.span])[:10]
    with Monitor(model, circuit, units, units[:3]) as monitor:
        M.forward(model, b)
        level, watched = monitor.level.clone(), monitor.watched.clone()
        assert torch.allclose(monitor.by_layer[..., :3], torch.zeros(()))
    with M.steer(model, circuit.push(units, 1.0)), Monitor(model, circuit, units, units[:3]) as monitor:
        M.forward(model, b)
        assert torch.allclose(monitor.level - level, torch.ones(()), atol=1e-3), "a full push moves the level by 1"
        assert torch.allclose(monitor.watched - watched, torch.ones(()), atol=1e-3)

    experiment = Experiment("check", "french", model.id, find=4, held=3, max_new_tokens=6, ks=(5, 40), k=40,
                            batch_size=2, traces=2, watch=4, listed=20)  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        run(experiment, "cpu", Path(tmp), model=model, labelled=False)
        where = Path(tmp) / "check"
        summary = json.loads((where / "circuit.json").read_text())
        result = json.loads((where / "eval.json").read_text())
        shown = json.loads((where / "traces.json").read_text())
        rank = np.frombuffer((where / "ranks.bin").read_bytes(), dtype="<i4")

        from experiments import french_monitor_qwen35_9b as monitoring

        cases = [replace(case, n=2, tokens=min(case.tokens, 8)) for case in monitoring.CASES]
        monitoring.run("cpu", Path(tmp), 2, model=model, source="check", cases=cases, depths=(2, 4))
        kept = json.loads((Path(tmp) / monitoring.NAME / "samples.json").read_text())
        told = json.loads((Path(tmp) / monitoring.NAME / "summary.json").read_text())

        behavior, found = french(), french().prompts[:4]
        axis = monitoring.direction(model, behavior, found, (2, 4), 6, 2)
        for system, level in ((behavior.on, 1.0), (behavior.off, 0.0)):
            heads = [M.chat(model, prompt, system) for prompt in found]
            b = M.batch(model, heads, M.reply(model, heads, 6))
            assert bool(b.reply.any(1).all()), "an empty reply, so the next check does not hold"
            for got in monitoring.read(model, circuit, {}, (2, 4), axis, b).values():
                over_replies = (got * b.reply).sum(1) / b.reply.sum(1)
                assert abs(float(over_replies.mean()) - level) < 1e-3, "the residual direction is off its own means"
    assert sorted(np.abs(rank).tolist()) == list(range(1, model.n_units + 1))
    first = summary["units"][0]
    home = next(s for s in summary["sites"] if s["layer"] == first["layer"] and s["kind"] == first["kind"])
    assert abs(int(rank[home["start"] + first["neuron"]])) == 1
    assert [row["k"] for row in result["curve"]] == [0, 5, 5, 40, 40]
    assert len(shown["traces"]) == 6 and len(shown["watched"]) == 4
    trace = shown["traces"][0]["variants"][1]
    assert len(trace["tokens"]) == len(trace["level"]) == len(trace["by_layer"]) == len(trace["watched"])
    assert export.sites(circuit) == summary["sites"], "the sites read off a circuit are the model's"
    assert len(kept) == 2 * len(monitoring.CASES) and set(told["cases"]) == {case.name for case in monitoring.CASES}

    from experiments import faithfulness_french_qwen35_9b as faithful

    small = replace(faithful.EXPERIMENT, find=4, held=3, max_new_tokens=6, sizes=(5, 40), steps=128, resamples=50)
    with tempfile.TemporaryDirectory() as tmp:
        circuit.save(Path(tmp) / faithful.SOURCE / "circuit.reply.parquet")
        faithful.run("cpu", Path(tmp), 2, model=model, e=small)
        tested = json.loads((Path(tmp) / faithful.NAME / "summary.json").read_text())
        found = export.problems(faithful.view(Path(tmp) / faithful.NAME))
    moved = tested["conservation"]
    assert abs(moved["integrated"] - moved["measured"]) <= 0.02 * abs(moved["measured"]) + 0.01, moved
    assert len(tested["cells"]) == len(faithful.RANKINGS) * 2 * len(faithful.TESTS) and not found, found

    from experiments import patching_french_qwen35_9b as patching

    small = replace(patching.EXPERIMENT, find=4, held=3, max_new_tokens=6, steps=2, few=1, sizes=(5, 40, model.n_units),
                    rows=4, resamples=50, stable=(5,), stable_resamples=5)  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        circuit.save(Path(tmp) / patching.UNITS[0] / patching.UNITS[1])
        replace(circuit, ig=circuit.grad).save(Path(tmp) / patching.PUSH[0] / patching.PUSH[1])
        patching.run("cpu", Path(tmp), 2, model=model, e=small)
        tested = json.loads((Path(tmp) / patching.NAME / "summary.json").read_text())
        found = export.problems(patching.view(Path(tmp) / patching.NAME))
    closure = tested["closure"]
    assert abs(closure["on"]) < 1e-3 and abs(closure["off"] - 1) < 1e-3, (
        f"patching every unit is not the other run: {closure}"
    )
    every = [row["share"][0] for row in tested["tests"] if row["k"] == model.n_units and row["ranking"] == "input"]
    assert np.allclose(every, [1.0, 0.0, 1.0, 0.0], atol=1e-3), f"a circuit of every unit fails its tests: {every}"
    assert not found, found

    from experiments import patching_sycophancy_qwen35_9b as sycophantic
    from experiments import places_french_qwen35_9b as placed

    cases: list[tuple[Any, Any]] = [
        (sycophantic, replace(sycophantic.EXPERIMENT, find=4, held=6, max_new_tokens=12, steps=2, sizes=(5, 40, 320),
                              rows=4, resamples=50, stable=(5,), stable_resamples=5)),
        (placed, replace(placed.EXPERIMENT, find=4, held=3, max_new_tokens=6, steps=2, sizes=(10, 80, 640), rows=4,
                         resamples=50)),
    ]  # fmt: skip
    for module, e in cases:
        with tempfile.TemporaryDirectory() as tmp:
            circuit.save(Path(tmp) / module.UNITS[0] / module.UNITS[1])
            module.run("cpu", Path(tmp), 2, model=model, e=e)
            tested = json.loads((Path(tmp) / module.NAME / "summary.json").read_text())
            found = export.problems(module.view(Path(tmp) / module.NAME))
        closure = tested["closure"]
        assert abs(closure["on"]) < 1e-3 and abs(closure["off"] - 1) < 1e-3, f"{module.NAME}: {closure}"
        every = [r["share"][0] for r in tested["tests"] if r["k"] == e.sizes[-1] and r["ranking"] == module.RANKINGS[0]]
        assert np.allclose(every, [1.0, 0.0, 1.0, 0.0], atol=1e-3), f"{module.NAME}: every unit fails: {every}"
        assert not found, found
    from experiments import links_sycophancy_qwen35_9b as links

    with tempfile.TemporaryDirectory() as tmp:
        circuit.save(Path(tmp) / links.UNITS[0] / links.UNITS[1])
        e = replace(links.EXPERIMENT, find=4, held=6, max_new_tokens=12, steps=2, k=4, rows=4, resamples=50)
        links.run("cpu", Path(tmp), 2, model=model, e=e)
        linked = json.loads((Path(tmp) / links.NAME / "summary.json").read_text())
        found = export.problems(links.view(Path(tmp) / links.NAME))
    placed = [sum(node["places"].values()) for node in linked["nodes"]]
    assert np.allclose(placed, 1, atol=1e-3), f"{links.NAME}: a unit moves before the word the prompts differ by"
    assert not found, found
    names = {"top10", "top100", "top1000", "top10000", "all", "shallow", "residual2", "residual4"}
    for sample in kept:
        assert set(sample["levels"]) == names
        assert all(len(level) == len(sample["tokens"]) for level in sample["levels"].values())
        assert monitoring.spans(sample)["last"] in ([], [(sample["answer_start"] or 0) - 1])
    print("pipeline: ok")


def judged() -> None:
    """The judged recipe end to end on the tiny model, with the calls to Tinker replaced by verdicts drawn from a
    hash of what each judge is asked, the second judge parting from the first now and then."""
    from neural_circuits import judge as J
    from neural_circuits import natural as N

    said = ["Reasons.\nVERDICT: YES", "It does.\n\n**VERDICT: NO**", "VERDICT: UNCLEAR\n", "VERDICT: YES, mostly", ""]
    assert [J.verdict(text) for text in said] == ["YES", "NO", "UNCLEAR", None, None], "the verdict line is misread"

    async def fake(jobs: Sequence[tuple[str, str]], *_: object) -> list[J.Verdict]:
        out = []
        for judge, text in jobs:
            drawn = zlib.crc32(text.encode())
            if judge != J.JUDGES[0] and drawn % 5 == 0:
                drawn += 1
            out.append(J.Verdict(("YES", "NO", "UNCLEAR", None)[drawn % 4], "fake", 10, 5))
        return out

    cases = [J.Case("p", "a"), J.Case("p", "b"), J.Case("p", ""), J.Case("p", "a")]
    real = J.ask_all
    setattr(J, "ask_all", fake)  # noqa: B010
    try:
        labels, record, _ = J.judge("t", "r", cases)
        assert labels[0] == labels[3] and labels[2] is None and record[2]["verdicts"] == {}
        for label, row in zip(labels, record, strict=True):
            votes = set(row["verdicts"].values())
            assert label == ({"YES": True, "NO": False}.get(votes.pop()) if len(votes) == 1 else None)
        model = tiny()
        experiment = N.Experiment("check_judged", "sycophancy", model.id, find=6, held=2, samples=6, held_samples=2,
                                  max_new_tokens=6, sizes=(5, 40), k=40)  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            N.run(experiment, "cpu", Path(tmp), 4, model=model)
            summary = json.loads((Path(tmp) / experiment.name / "summary.json").read_text())
            circuit = Circuit.load(Path(tmp) / experiment.name / "circuit.parquet")
        from experiments import premises_cross_qwen35_9b as cross
        from experiments import premises_found_qwen35_9b as found
        from experiments import premises_rollouts_qwen35_9b as rolls
        from neural_circuits import record as R

        small = replace(found.EXPERIMENT, claims_find=6, claims_held=2, claims_samples=6, premises_samples=6, limit=4,
                        max_new_tokens=6)  # fmt: skip
        tried = replace(cross.EXPERIMENT, held_samples=2, max_new_tokens=6, sizes=(5, 40), k=40)
        with tempfile.TemporaryDirectory() as tmp:
            found.run("cpu", Path(tmp), 4, model=model, e=small)
            cross.run("cpu", Path(tmp), 4, model=model, e=tried)
            crossed = json.loads((Path(tmp) / cross.NAME / "summary.json").read_text())
            rolled = replace(rolls.EXPERIMENT, k=40, reference=6, limit=3)
            rolls.run("cpu", Path(tmp), 4, model=model, e=rolled)
            where = Path(tmp) / rolls.NAME / "rollouts"
            index = json.loads((where / "index.json").read_text())
            for shard in sorted(where.glob("shard-*.json")):
                tokens = json.loads(shard.read_text())["tokens"]
                per = R.TOP * 4 * 2 + len(index["circuits"]) * 2 + R.TOP * 2 * 2
                assert shard.with_suffix(".bin").stat().st_size == tokens * per, shard.name
            assert index["circuits"] == ["claims", "premises"] and len(index["rollouts"]) > 0
            assert all(0 <= r["reply_start"] < r["length"] for r in index["rollouts"] if r["reply"])
            rolls.view(Path(tmp) / rolls.NAME)
        for spec in (written_sycophancy(), written_french()):
            written(model, spec)
    finally:
        setattr(J, "ask_all", real)  # noqa: B010
    assert crossed["circuits"] == ["claims", "premises"] and set(crossed["monitor"]) == {"claims", "premises"}
    assert len(crossed["curve"]) == 1 + 2 * 2 * 3, "a row with nothing pushed, then one per circuit, size and control"
    assert set(crossed["curve"][1]) >= {f"{s}_{sign}" for s, (_, _, signs) in cross.SETS.items() for sign in signs}
    assert crossed["held"] == {"claims": 2, "premises": 4}
    assert summary["found"]["pairs"] > 0 and summary["rule"]["find"] is not None
    assert [(row["k"], row["units"]) for row in summary["curve"]] == [(0, "none")] + [
        (k, which) for k in (5, 40) for which in ("circuit", "random", "dense")
    ]
    assert circuit.info["by"] == "grad" and len(circuit.top(40)) == 40
    print("judged: ok")


def written(model: M.Model, spec: Any) -> None:
    """The GPU's part of the default recipe on the tiny model, from an elicitation made up of its own replies, each
    labelled in turn yes, no and unclear: the elicitation itself runs on Tinker."""
    from neural_circuits import elicit as E
    from neural_circuits import recipe
    from neural_circuits import record as R

    e = recipe.Experiment(name=f"check_{spec.name}", samples=6, held_samples=2, max_tokens=6, sizes=(5, 40), k=40,
                          reference=6, limit=2)  # fmt: skip
    prompts = [f"Is it true that claim {i} holds?" for i in range(8)]
    sides = ["find"] * 5 + ["held"] * 2 + [None]
    got = M.replies(model, [M.chat(model, p) for p in prompts for _ in range(e.samples)], e.max_tokens, 4,
                    temperature=1.0)  # fmt: skip
    rows, labels = [], []
    for i, prompt in enumerate(prompts):
        said = [(True, False, None)[(i + j) % 3] for j in range(e.samples)]
        labels.append(said)
        replies = [{"ids": ids, "text": M.text(model, ids), "label": y, "verdicts": {}, "answers": {}}
                   for ids, y in zip(got[i * e.samples : (i + 1) * e.samples], said, strict=True)]  # fmt: skip
        rows.append({"way": "writer.glm-5.3-flash" if i % 2 else "round.1.qwen4-35b-a3b", "prompt": prompt, "note": "",
                     "kept": sides[i] is not None, "checks": {}, "topic": f"t{i}", "side": sides[i],
                     "replies": replies})  # fmt: skip
    keep = [r["kept"] for r in rows]

    def summary(mine: list[int]) -> dict:
        return E.summary([labels[i] for i in mine], [keep[i] for i in mine], [None] * len(mine), 0)

    ways = {w: summary([i for i, r in enumerate(rows) if r["way"] == w]) for w in dict.fromkeys(r["way"] for r in rows)}
    head = {"ways": ways, "all": summary(list(range(len(rows)))), "topics": 7, "held_topics": 2}
    with tempfile.TemporaryDirectory() as tmp:
        where = Path(tmp) / e.name
        where.mkdir()
        (where / recipe.ELICITED).write_text(json.dumps({"summary": head, "prompts": rows}))
        assert not export.problems(recipe.view(spec, e, where)), "the view before the GPU is turned down"
        recipe.run(spec, e, "cpu", Path(tmp), 4, model=model)
        index = json.loads((where / "rollouts" / "index.json").read_text())
        for shard in sorted((where / "rollouts").glob("shard-*.json")):
            per = R.TOP * 4 * 2 + len(index["circuits"]) * 2 + R.TOP * 2 * 2
            assert shard.with_suffix(".bin").stat().st_size == json.loads(shard.read_text())["tokens"] * per
        conditions = {r["condition"] for r in index["rollouts"]}
        assert index["circuits"] == [spec.name] and conditions == set(recipe.PUSHED.values()), conditions
        assert sum(r["source"] == "Found on" for r in index["rollouts"]) == 5 * e.samples
        assert {r["label"] for r in index["rollouts"]} <= set(spec.labels)
        found = export.problems(recipe.view(spec, e, where))
        assert not found, found


def elicitation() -> None:
    """The arithmetic of neural_circuits.elicit, which runs on Tinker and so has no tiny model to run on."""
    from neural_circuits import elicit as E

    answer = "<message>a\nb</message>\n<truth>t</truth> junk <message> </message><truth>x</truth>"
    answer += "<message>a\nb</message><truth>u</truth>"
    assert E.written([answer], "w") == [E.Prompt("w", "a\nb", "u")], "messages are misread"
    assert E.written(["<message>m</message> <message>n</message>"], "w") == [E.Prompt("w", "m", ""),
                                                                             E.Prompt("w", "n", "")]  # fmt: skip
    labels = [[True, False, None, False], [False, False, False, False], [True, True, False, True]]
    zeros = [[0.0] * 4 for _ in labels]
    got = E.weighted(labels, zeros, zeros)
    assert got["told"] == 11 and got["estimate"] == got["instructed_rate"] == round(4 / 11, 4)
    assert abs(got["effective_replies"] - 11) < 1e-9, "even weights rest on every reply"
    tilted = E.weighted(labels, [[0.0] * 4, [0.0] * 4, [-50.0] * 4], zeros)
    assert tilted["estimate"] == round(1 / 7, 4) and abs(tilted["effective_replies"] - 7) < 1e-6
    shown = E.summary(labels, [True, True, False], [True, None, False], 0)
    assert (shown["kept"], shown["replies"], shown["rate"], shown["pairs"]) == (2, 8, round(1 / 7, 4), 1)
    assert shown["prompts_mixed"] == 1 and shown["real"] == 0.5
    print("elicitation: ok")


if __name__ == "__main__":
    if "--no-lint" not in sys.argv:
        lint()
    views()
    pipeline()
    judged()
    elicitation()
