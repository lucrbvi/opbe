"""How fast vLLM generates the replies of a control table on Qwen3.5-9B, against this project's transformers code.

The question is whether moving generation to vLLM is worth what it takes. vLLM batches continuously (a finished
reply leaves its row to the next prompt), runs the decoding step as CUDA graphs, and has its own kernels for the
Gated DeltaNet layers. It cannot push units by itself: plugins such as vllm-lens hook the decoder layers' outputs,
loop over the requests in Python and turn the CUDA graphs off, and a push of this project's units would need hooks
on the inputs of every down and out projection, with one push per request. It also pins its own torch and
transformers, so it runs in an image of its own (scripts/modal_run.py --engine vllm), and the means and the
gradient would stay on transformers.

So this measures the best vLLM can do here, with no push: the 216 prompts of inference_qwen35_9b (the held prompts of
the three sets, three times over) answered with 24 greedy tokens, and four times as many, with the startup apart. Three
setups, each in a process of its own: CUDA graphs with the recurrent states in float32 (what this project's code kept
then), CUDA graphs with them in bf16, and eager with float32 (what a hooking plugin would run). No prefix caching: a
push changes the states of the prompt too. The page sets it against state_precision_qwen35_9b, this project's code on
the same prompts.

    uv run modal run scripts/modal_run.py --experiment vllm_qwen35_9b --gpu L40S --batch-size 256 --engine vllm
"""

import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

from neural_circuits.behaviors import french

NAME = "vllm_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
FIND, HELD, TOKENS = 32, 24, 24
SETUPS = {
    "graphs, float32 states": {"mamba_cache_dtype": "float32", "mamba_ssm_cache_dtype": "float32"},
    "graphs, bf16 states": {"mamba_cache_dtype": "bfloat16", "mamba_ssm_cache_dtype": "bfloat16"},
    "eager, float32 states": {
        "mamba_cache_dtype": "float32",
        "mamba_ssm_cache_dtype": "float32",
        "enforce_eager": True,
    },  # fmt: skip
}


def prompts() -> list[list[int]]:
    """The token ids of the 216 prompts: each held prompt under each set's system prompt, three times over."""
    from transformers import AutoTokenizer

    tok: Any = AutoTokenizer.from_pretrained(MODEL)
    behavior = french()
    held = behavior.prompts[FIND : FIND + HELD]
    asked = [(behavior.on, held), (behavior.off, held), (None, behavior.natural[:HELD])]
    out = []
    for system, users in asked * 3:
        for user in users:
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            out.append(tok(text, add_special_tokens=False).input_ids)
    return out


def measure(setup: dict, max_num_seqs: int, queue) -> None:
    """One setup in its own process, so that the next starts on a free card: startup, then two timed batches."""
    import torch
    from vllm import LLM, SamplingParams  # ty: ignore[import-not-found]
    from vllm.inputs import TokensPrompt  # ty: ignore[import-not-found]

    ids = prompts()
    start = time.perf_counter()
    llm = LLM(MODEL, dtype="bfloat16", language_model_only=True, enable_prefix_caching=False, max_model_len=4096,
              gpu_memory_utilization=0.85, max_num_seqs=max_num_seqs, seed=0, **setup)  # fmt: skip
    got: dict = {"startup_seconds": round(time.perf_counter() - start, 1)}
    params = SamplingParams(temperature=0.0, max_tokens=TOKENS)
    llm.generate([TokensPrompt(prompt_token_ids=p) for p in ids[:8]], params, use_tqdm=False)
    for name, batch in (("216", ids), ("864", ids * 4)):
        torch.cuda.synchronize()
        start = time.perf_counter()
        outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in batch], params, use_tqdm=False)
        seconds = time.perf_counter() - start
        tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        got[name] = {"seconds": round(seconds, 2), "tokens_per_second": round(tokens / seconds)}
        if name == "216":
            got["replies"] = [list(o.outputs[0].token_ids) for o in outs]
    got["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    queue.put(got)


def run(device: str, out: Path, batch_size: int) -> dict:
    import torch

    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    started, seconds = time.perf_counter(), {}
    setups: dict[str, dict] = {}
    context = multiprocessing.get_context("spawn")
    for name, setup in SETUPS.items():
        queue = context.Queue()
        process = context.Process(target=measure, args=(setup, batch_size, queue))
        start = time.perf_counter()
        process.start()
        try:
            setups[name] = queue.get(timeout=900)
        except Exception as error:  # noqa: BLE001
            setups[name] = {"error": repr(error)}
        process.join()
        seconds[name.replace(", ", "_").replace(" ", "_")] = round(time.perf_counter() - start, 1)
        print(NAME, name, {k: v for k, v in setups[name].items() if k != "replies"}, flush=True)
    summary = {"prompts": 216, "tokens": TOKENS, "setups": setups}
    (where / "summary.json").write_text(json.dumps(summary))
    gpu = torch.cuda.get_device_name(0)
    peaks = [s["peak_gpu_gb"] for s in setups.values() if "peak_gpu_gb" in s]
    report = {"experiment": NAME, "model": MODEL, "device": device, "gpu": gpu, "peak_gpu_gb": max(peaks, default=None),
              "seconds": seconds, "total_seconds": round(time.perf_counter() - started, 1)}  # fmt: skip
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    from neural_circuits import export

    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    ours = where.parent / "state_precision_qwen35_9b"
    theirs = json.loads((ours / "summary.json").read_text())
    loading = json.loads((ours / "report.json").read_text())["seconds"]["load"]
    setups = {name: got for name, got in summary["setups"].items() if "error" not in got}
    label = {"graphs, float32 states": "CUDA graphs, states in float32",
             "graphs, bf16 states": "CUDA graphs, states in bf16",
             "eager, float32 states": "Eager, states in float32"}  # fmt: skip
    most = str(4 * summary["prompts"])
    sizes = sorted({int(name.split("_")[1]) for name in theirs["speed"]})
    mine = {p: theirs["speed"][f"{p}_{sizes[-1]}"]["tokens_per_second"] for p in ("float32", "bf16")}
    vllm = {p: setups[f"graphs, {p} states"][most]["tokens_per_second"] for p in mine}
    eager = setups["eager, float32 states"][most]["tokens_per_second"]
    rate = {label[name]: got[most]["tokens_per_second"] for name, got in setups.items()}
    rate |= {f"Transformers, states in {p}": value for p, value in mine.items()}
    startup = {label[name]: got["startup_seconds"] for name, got in setups.items()}
    tokens = lambda value: say(value, unit="tokens/s", digits=0)  # noqa: E731
    seconds = lambda value: say(value, unit="s", digits=1)  # noqa: E731
    x = lambda value: say(value, unit="×")  # noqa: E731

    replies = {name: got["replies"] for name, got in setups.items()}
    base = replies.pop("graphs, float32 states")
    differ = {label[name]: sum(a != b for a, b in zip(base, got, strict=True)) / len(base)
              for name, got in replies.items()}  # fmt: skip
    changed = say(differ["CUDA graphs, states in bf16"], "percent")
    mine_changed = say(1 - theirs["same_greedy_replies_plain"], "percent")

    return export.view(
        MODEL,
        "Is it worth moving generation to vLLM?",
        [
            f"With no push, vLLM writes {tokens(vllm['float32'])} with states in float32 and {tokens(vllm['bf16'])} "
            f"in bf16: {x(vllm['float32'] / mine['float32'])} and {x(vllm['bf16'] / mine['bf16'])} the speed of this "
            "project's code.",
            f"CUDA graphs give nothing here: eager writes {tokens(eager)} against {tokens(vllm['float32'])}.",
            f"Not worth it now: starting the engine takes {seconds(min(startup.values()))} to "
            f"{seconds(max(startup.values()))} against {seconds(loading)} to load the model in transformers, and "
            "pushes would need hooks of our own.",
            f"States in bf16 change {changed} of the greedy replies in vLLM, against {mine_changed} of the unpushed "
            "ones in this project's code.",
        ],
        [
            export.bars(
                "Generation speed, vLLM against this project's code",
                takeaway=f"The fastest setup of vLLM writes {tokens(max(vllm.values()))}, "
                f"{x(max(vllm.values()) / max(mine.values()))} the fastest of this project's code.",
                read=f"A bar is the tokens written a second while generating greedy replies of {summary['tokens']} "
                f"tokens: {most} with no push in vLLM, {theirs['rows']} pushed or not, twice over in batches of "
                f"{sizes[-1]}, with transformers.",
                rows=dict(sorted(rate.items(), key=lambda item: item[1])),
                format="number",
                unit="tokens/s",
                digits=0,
            ),
            export.bars(
                "Seconds to start, vLLM against this project's code",
                takeaway=f"The first start took {seconds(max(startup.values()))}; even eager takes "
                f"{seconds(startup['Eager, states in float32'])}, against {seconds(loading)} to load transformers.",
                read="A bar is the seconds from starting the engine to its being ready. The setups of vLLM started "
                "one after another in this order, so only the first compiled from nothing.",
                rows=startup | {"Transformers, loading the model": loading},
                format="number",
                unit="s",
                digits=1,
            ),
            export.bars(
                "Greedy replies that differ from CUDA graphs with states in float32",
                takeaway=f"Eager mode changes {say(differ['Eager, states in float32'], 'percent')} of the replies; "
                f"states in bf16 change {changed}, against {mine_changed} in this project's code.",
                read=f"A bar is the share of the {say(len(base), 'count')} greedy replies of a vLLM setup that are "
                "not the same to the token as those of CUDA graphs with states in float32.",
                rows=differ,
            ),
        ],
    )
