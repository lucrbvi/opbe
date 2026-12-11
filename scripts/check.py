"""The deterministic checks: the linters, then the whole pipeline on a tiny random model built like Qwen3.5 (Gated
DeltaNet and gated attention layers), on CPU in a few seconds. It says whether the code holds together, and nothing
about any real model: the weights are noise.

    uv run python scripts/check.py
"""

import json
import subprocess
import sys
import tempfile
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
    names = {"top10", "top100", "top1000", "top10000", "all", "shallow", "residual2", "residual4"}
    for sample in kept:
        assert set(sample["levels"]) == names
        assert all(len(level) == len(sample["tokens"]) for level in sample["levels"].values())
        assert monitoring.spans(sample)["last"] in ([], [(sample["answer_start"] or 0) - 1])
    print("pipeline: ok")


if __name__ == "__main__":
    if "--no-lint" not in sys.argv:
        lint()
    pipeline()
