"""The deterministic checks: the linters, then the whole pipeline on a tiny random model built like Qwen3.5 (Gated
DeltaNet and gated attention layers), on CPU in a few seconds. It says whether the code holds together, and nothing
about any real model: the weights are noise.

    uv run python scripts/check.py

With --keep, the run on the tiny model stays in data/circuits/check, so that the explorer in web/ has something to
draw before any experiment has run. Its numbers mean nothing.
"""

import json
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from neural_circuits import model as M
from neural_circuits.circuit import Circuit, Monitor, find, reply_means
from neural_circuits.run import Experiment, run

ROOT = Path(__file__).resolve().parent.parent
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


def pipeline(keep: bool) -> None:
    model = tiny()
    heads = [M.chat(model, "Why is the sky blue?", "Always answer in French."), M.chat(model, "Hi")]

    kinds = [(s.layer, s.kind, s.width) for s in model.sites]
    assert kinds == [(layer, kind, width) for layer in range(4) for kind, width in (("attn", 32), ("mlp", 48))], kinds

    together = M.reply(model, heads, 6)
    alone = [M.reply(model, [head], 6)[0] for head in heads]
    assert together == alone, "padding changes the replies"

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

    means = reply_means(model, b)
    assert means.shape == (2, model.n_units)
    site = model.sites[3]
    with M.tap([site], lambda s, x: seen.__setitem__(2, x.clone())):
        M.forward(model, b)
    assert torch.allclose(means[0, site.span], seen[2][0][b.reply[0]].mean(0), atol=1e-5)

    from neural_circuits.behaviors import french

    circuit, _ = find(model, french(), french().prompts[:4], 6, 2)
    with tempfile.TemporaryDirectory() as tmp:
        circuit.save(Path(tmp) / "circuit.parquet")
        again = Circuit.load(Path(tmp) / "circuit.parquet")
    for name in ("layer", "kind", "neuron", "on", "off", "std", "write"):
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
        if keep:
            run(experiment, "cpu", model=model, labelled=False)
        run(experiment, "cpu", Path(tmp), model=model, labelled=False)
        where = Path(tmp) / "check"
        summary = json.loads((where / "circuit.json").read_text())
        result = json.loads((where / "eval.json").read_text())
        shown = json.loads((where / "traces.json").read_text())
        rank = np.frombuffer((where / "ranks.bin").read_bytes(), dtype="<i4")
        index = json.loads((Path(tmp) / "index.json").read_text())
    assert sorted(np.abs(rank).tolist()) == list(range(1, model.n_units + 1))
    first = summary["units"][0]
    home = next(s for s in summary["sites"] if s["layer"] == first["layer"] and s["kind"] == first["kind"])
    assert abs(int(rank[home["start"] + first["neuron"]])) == 1
    assert [row["k"] for row in result["curve"]] == [0, 5, 5, 40, 40]
    assert len(shown["traces"]) == 6 and len(shown["watched"]) == 4
    trace = shown["traces"][0]["variants"][1]
    assert len(trace["tokens"]) == len(trace["level"]) == len(trace["by_layer"]) == len(trace["watched"])
    assert index[0]["name"] == "check"
    print("pipeline: ok")


if __name__ == "__main__":
    if "--no-lint" not in sys.argv:
        lint()
    pipeline("--keep" in sys.argv)
