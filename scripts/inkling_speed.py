"""Whether Inkling 2 Mini fits a card and how fast it runs there, before GRNA is taught its neurons: its weights, whose
experts transformers dequantises to bf16 when it loads them, its decoding, a pass that reads replies' log-probabilities,
and a pass that holds the gradient with respect to a steer of every attention neuron, at several numbers of rows. It
also says how far a reply read in a padded batch is from the same reply read alone, and shows replies as the model
writes them, special tokens included, at the lowest reasoning effort. What it prints goes to gpu.toml by hand.

    uv run modal run scripts/inkling_speed.py --experiment sycophancy_written_qwen35_9b --batch-size 64
"""

import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal_run  # noqa: E402

MODEL = "thinkingmachines/Inkling-2-Mini"
PROMPTS, TOKENS, SHOWN = 128, 96, 3
GRAD_ROWS = (4, 16)

app = modal.App("grna-inkling")
image = modal_run.image.add_local_python_source("modal_run")


def run(lm: Any, tok: Any, messages: list[str], batch_size: int, tokens: int = TOKENS) -> dict:
    """The measures on a loaded model, on a GPU or not: memory is only read on a GPU."""
    import torch

    device, gpu = lm.device, lm.device.type == "cuda"
    stack, config = lm.model.language_model, lm.model.language_model.config
    tok.padding_side, tok.pad_token = "left", tok.pad_token or tok.eos_token

    def timed(make):
        torch.cuda.synchronize() if gpu else None
        started = time.perf_counter()
        out = make()
        torch.cuda.synchronize() if gpu else None
        return out, round(time.perf_counter() - started, 2)

    def peak() -> float:
        return round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else 0.0

    def fresh() -> int:
        torch.cuda.reset_peak_memory_stats() if gpu else None
        return torch.cuda.memory_allocated() if gpu else 0

    chats = [tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True,
                                     reasoning_effort="none") for m in messages]  # fmt: skip
    heads = [tok(c, add_special_tokens=False).input_ids for c in chats]

    def padded(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for n, row in enumerate(rows):
            ids[n, width - len(row) :] = torch.tensor(row)
            mask[n, width - len(row) :] = 1
        return ids.to(device), mask.to(device)

    @torch.no_grad()
    def decode(rows: list[int], size: int, least: int) -> list[list[int]]:
        """Greedy replies of at least least tokens: tokens of them so that every reply is as long, for the timings."""
        out = []
        for start in range(0, len(rows), size):
            ids, mask = padded([heads[i] for i in rows[start : start + size]])
            got = lm.generate(input_ids=ids, attention_mask=mask, max_new_tokens=tokens, min_new_tokens=least,
                              do_sample=False, pad_token_id=tok.pad_token_id)  # fmt: skip
            out += got[:, ids.shape[1] :].tolist()
        return out

    def logprobs(rows: list[int]) -> torch.Tensor:
        """Each row's reply log-probability per token, the head and its reply read in one padded batch."""
        ids, mask = padded([heads[i] + replies[i] for i in rows])
        logits = lm.logit_softcap(lm.lm_head(stack(input_ids=ids, attention_mask=mask).last_hidden_state))
        picked = logits[:, -tokens - 1 : -1].float().log_softmax(-1).gather(-1, ids[:, -tokens:, None])[..., 0]
        return picked.mean(1)

    whole = list(range(len(heads)))
    fresh()
    replies, first = timed(lambda: decode(whole, batch_size, tokens))  # compiles and tunes the kernels
    seconds = {"first_decode": first}
    _, seconds["decode"] = timed(lambda: decode(whole, batch_size, tokens))
    memory = {"decode": peak()}
    _, seconds["decode_half"] = timed(lambda: decode(whole, max(1, batch_size // 2), tokens))
    with torch.no_grad():
        fresh()
        together, seconds["read"] = timed(lambda: torch.cat([logprobs(whole[i : i + batch_size])
                                                             for i in range(0, len(whole), batch_size)]))  # fmt: skip
        memory["read"] = peak()
        alone = torch.cat([logprobs([i]) for i in whole[:16]])
    apart = (together[:16] - alone).abs()

    sites = [layer.self_attn.o_proj.linear for layer in stack.layers]
    gradient: dict = {}
    for rows in GRAD_ROWS:
        steers = [torch.zeros(s.in_features, device=device, requires_grad=True) for s in sites]
        hooks = [s.register_forward_pre_hook(lambda _m, args, steer=steer: ((args[0].float() + steer).to(args[0]),))
                 for s, steer in zip(sites, steers, strict=True)]  # fmt: skip
        held = fresh()
        try:
            _, took = timed(lambda rows=rows: logprobs(whole[:rows]).sum().backward())
            read = rows * max(len(heads[i]) + tokens for i in whole[:rows])
            used = (torch.cuda.max_memory_allocated() - held) / 2**20 if gpu else 0.0
            gradient[rows] = {
                "seconds": took,
                "peak_gb": peak(),
                "tokens": read,
                "mb_per_token": round(used / read, 2),
                "steers_with_gradient": sum(s.grad is not None and bool(s.grad.any()) for s in steers),
            }
        except torch.OutOfMemoryError:
            gradient[rows] = "out of memory"
        for hook in hooks:
            hook.remove()
        del steers
        torch.cuda.empty_cache() if gpu else None

    written = sum(len(r) for r in replies)
    return {
        "prompts": len(heads), "batch_size": batch_size, "layers": config.num_hidden_layers,
        "layer_applications": config.total_num_hidden_layers,
        "experts": [config.n_routed_experts, config.num_experts_per_tok, config.moe_intermediate_size],
        "attention_neurons_a_layer": sites[0].in_features,
        "prompt_tokens": [min(map(len, heads)), max(map(len, heads))],
        "seconds": seconds, "peak_gpu_gb": memory, "gradient": gradient,
        "tokens_per_second": {"batch": round(written / seconds["decode"]),
                              "half_batch": round(written / seconds["decode_half"])},
        "nats_per_token_apart_alone": {"mean": float(apart.mean()), "max": float(apart.max())},
        "head": chats[0][-200:],
        "shown": [tok.decode(r, skip_special_tokens=False) for r in decode(whole[:SHOWN], SHOWN, 0)],
    }  # fmt: skip


@app.function(image=image, gpu="A100-80GB", cpu=4, memory=96 * 1024, timeout=40 * 60,
              volumes={"/cache/hf": modal_run.weights, "/data": modal_run.results})  # fmt: skip
def measure(experiment: str, batch_size: int) -> dict:
    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    from grna import recipe

    started = time.perf_counter()
    # loaded as Neuron Lens loads a model, weights frozen: the gradient is taken with respect to steers alone
    lm = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    loading = round(time.perf_counter() - started, 1)
    modal_run.weights.commit()
    loaded = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    kept = [m["prompt"] for m in recipe.load(Path("/data/circuits") / experiment / "elicit")[0] if m["kept"]]
    report = run(lm, AutoTokenizer.from_pretrained(MODEL), kept[:PROMPTS], batch_size)
    return {"device": torch.cuda.get_device_name(0), "model": MODEL, "load_seconds": loading, "loaded_gb": loaded,
            **report}  # fmt: skip


@app.local_entrypoint()
def main(experiment: str, batch_size: int):
    print(measure.remote(experiment, batch_size))
