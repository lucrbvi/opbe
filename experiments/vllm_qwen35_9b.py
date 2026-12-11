"""How fast vLLM generates the replies of a control table on Qwen3.5-9B, against this project's transformers code.

The question is whether moving generation to vLLM is worth what it takes. vLLM batches continuously (a finished
reply leaves its row to the next prompt), runs the decoding step as CUDA graphs, and has its own kernels for the
Gated DeltaNet layers. It cannot push units by itself: plugins such as vllm-lens hook the decoder layers' outputs,
loop over the requests in Python and turn the CUDA graphs off, and a push of this project's units would need hooks
on the inputs of every down and out projection, with one push per request. It also pins its own torch and
transformers, so it runs in an image of its own (scripts/modal_run.py --engine vllm), and the means and the
gradient would stay on transformers.

So this measures the best vLLM can do here, with no push: the 216 prompts of inference_qwen35_9b (the held prompts
of the three sets, three times over) answered with 24 greedy tokens, and four times as many, with the startup
apart. Three setups, each in a process of its own: CUDA graphs with the recurrent states in float32 (what this
project's code keeps), CUDA graphs with them in bf16, and eager with float32 (what a hooking plugin would run). No
prefix caching: a push changes the states of the prompt too, so cached prefixes would be wrong under pushes.

What the run of 2026-12-11 (commit dfe0881) showed on an L40S. vLLM generates 2,394 tokens a second with float32
states and 3,073 with bf16 ones (864 replies), against 1,651 and 2,521 for this project's code in its largest
batches (state_precision_qwen35_9b): 1.45 and 1.22 times, before any push. CUDA graphs give nothing here (eager:
2,380), as with transformers' static cache. Starting the engine took 153 s the first time (compiling, with cold
caches), 58 s once compiled, 31 s eager, against 10 s to load the model in transformers. The peak memory was not
read: the engine runs in a process of its own. Verdict: not worth it now. Generation is 1 to 5 minutes of a run,
so the startup eats most of the gain, the pushes would need hooks of our own on every projection, one push per
request, and the means, the levels, the fluency and the gradient would still need transformers, a second copy of
the weights on the card or a swap. It would pay for long generations (thousands of tokens) or a long-lived server.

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

    summary = json.loads((where / "summary.json").read_text())
    rows = {}
    for name, got in summary["setups"].items():
        if "error" in got:
            rows[name] = [None, None, None, None]
            continue
        rows[name] = [got["startup_seconds"], got["216"]["seconds"], got["864"]["seconds"],
                      got["864"]["tokens_per_second"]]  # fmt: skip
    return {
        "model": MODEL,
        "sections": [
            export.table(
                f"vLLM, {summary['prompts']} and 864 replies of {summary['tokens']} tokens, no push",
                ["startup s", "216 s", "864 s", "tokens a second"],
                rows,
                False,
            ),  # fmt: skip
        ],
    }
