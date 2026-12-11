"""Whether the Gated DeltaNet recurrent states of Qwen3.5-9B can be kept in bf16 instead of float32 while decoding,
and what it saves.

Decoding is bound by moving these states (inference_qwen35_9b): 48 MB a sequence in float32, read and written at
every token. Kept in bf16 they would be half that, but every token would round them, and the rounding would add up
along the reply. Only generation keeps states between tokens: the forward passes of the means, the levels, the
fluency and the gradient run the chunked kernel over whole sequences and are left alone either way.

Three measures. Speed: the 216 pushed replies of inference_qwen35_9b and 72 unpushed ones, in batches of 216 rows and of
twice that, with either state. Drift: the float32 replies decoded again token by token with either state, each step
forced to the float32 reply's token (generate with a processor that allows only that token), against a full forward pass
over the same tokens, which keeps no state between tokens: the Kullback-Leibler divergence of the next-token
distributions, step by step, and how often their first choice agrees. The float32 state against the full pass is the
floor, what the kernels' own rounding already gives. Consequences: the share of greedy replies that come out the same,
and the rate of French replies per job, with either state.

    uv run modal run scripts/modal_run.py --experiment state_precision_qwen35_9b --gpu L40S --batch-size 216
"""

import json
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import LogitsProcessor

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import french
from neural_circuits.circuit import Circuit
from neural_circuits.evaluate import TRIES, pushed, system_of
from neural_circuits.run import OUT, Clock

NAME = "state_precision_qwen35_9b"
MODEL = "Qwen/Qwen3.5-9B"
SOURCE = "scores_french_qwen35_9b"
FIND, HELD, TOKENS = 32, 24, 24
SEED = 0
FORCED_ROWS, FORCED_TOKENS = 96, 20


@contextmanager
def kept(half: bool) -> Generator[None]:
    """While open, the recurrent states are kept in bf16 between tokens when half, in float32 otherwise."""
    M.decoding_states(half)
    try:
        yield
    finally:
        M.decoding_states()


def timed(fn: Callable[[], object]) -> tuple[object, float, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, round(time.perf_counter() - start, 2), round(torch.cuda.max_memory_allocated() / 2**30, 1)


class Forced(LogitsProcessor):
    """Allows only the given token at each step: generation follows a reply decided beforehand."""

    def __init__(self, tokens: torch.Tensor):
        self.tokens, self.step = tokens, 0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        out = torch.full_like(scores, -torch.inf)
        out.scatter_(1, self.tokens[:, self.step : self.step + 1], 0.0)
        self.step += 1
        return out


def forced(model: M.Model, heads: list[str], tokens: torch.Tensor) -> torch.Tensor:
    """[rows, steps, vocab] float32 log-probabilities of decoding, step by step, along the given replies."""
    b = M.batch(model, heads)
    out = model.lm.generate(input_ids=b.ids, attention_mask=b.mask, max_new_tokens=tokens.shape[1], do_sample=False,
                            temperature=None, top_p=None, top_k=None, pad_token_id=model.tok.pad_token_id,
                            logits_processor=[Forced(tokens.to(model.device))], output_logits=True,
                            return_dict_in_generate=True)  # fmt: skip
    return torch.stack(out.logits, 1).float().log_softmax(-1)


def whole(model: M.Model, heads: list[str], tokens: torch.Tensor) -> torch.Tensor:
    """The same log-probabilities from one forward pass over the prompts and the replies, with no state kept."""
    b = M.batch(model, heads, tokens.tolist())
    logits = M.forward(model, b)
    steps = b.last[:, None] + torch.arange(tokens.shape[1], device=model.device)
    return logits.gather(1, steps[..., None].expand(-1, -1, logits.shape[-1])).float().log_softmax(-1)


def drift(p: torch.Tensor, q: torch.Tensor) -> dict:
    """How far two [rows, steps, vocab] log-probabilities are: KL(p || q) by step, and the first choice."""
    kl = (p.exp() * (p - q)).sum(-1)
    short = lambda v: float(f"{float(v):.3g}")  # noqa: E731
    return {
        "kl_mean": short(kl.mean()),
        "kl_by_step": [short(v) for v in kl.mean(0)],
        "kl_p99": short(kl.flatten().quantile(0.99)),
        "same_first_choice": round(float((p.argmax(-1) == q.argmax(-1)).float().mean()), 4),
    }


def run(device: str, out: Path, batch_size: int, loaded: M.Model | None = None) -> dict:
    where = out / NAME
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(NAME)
    model = loaded or M.load(MODEL, device)
    circuit = Circuit.load(out / SOURCE / "circuit.reply.parquet").by("grad")
    clock.lap("load")

    behavior = french()
    held = behavior.prompts[FIND : FIND + HELD]
    prompts = {"on": held, "off": held, "natural": behavior.natural[:HELD]}
    jobs = [(asked, sign * pushed(model, circuit, 1000, which, SEED))
            for which in ("circuit", "random", "dense") for asked, sign, _ in TRIES.values()]  # fmt: skip
    plain = [(asked, None) for asked in ("on", "off", "natural")]
    heads, pushes, owner, users = [], [], [], []
    for index, (asked, push) in enumerate(plain + jobs):
        heads += [M.chat(model, p, system_of(behavior, asked)) for p in prompts[asked]]
        pushes += [push] * len(prompts[asked])
        owner += [index] * len(prompts[asked])
        users += list(prompts[asked])
    for half in (False, True):
        with kept(half):
            M.replies(model, heads[:batch_size], TOKENS, batch_size, pushes[:batch_size])
    clock.lap("warm")

    summary: dict = {"rows": len(heads), "tokens": TOKENS, "speed": {}}
    got = {}
    for name, half in (("float32", False), ("bf16", True)):
        for size in (batch_size, 2 * batch_size):
            try:
                with kept(half):
                    replies, seconds, peak = timed(
                        lambda size=size: M.replies(
                            model, heads * (size // batch_size), TOKENS, size, pushes * (size // batch_size)
                        )  # fmt: skip
                    )
                assert isinstance(replies, list)
                got.setdefault(name, replies[: len(heads)])
                speed = round(sum(map(len, replies)) / seconds)
                summary["speed"][f"{name}_{size}"] = {"seconds": seconds, "peak_gb": peak, "tokens_per_second": speed}
            except torch.OutOfMemoryError:
                summary["speed"][f"{name}_{size}"] = {"error": "out of memory"}
                torch.cuda.empty_cache()
            print(NAME, name, size, summary["speed"][f"{name}_{size}"], flush=True)
    clock.lap("speed")

    same = [a == b for a, b in zip(got["float32"], got["bf16"], strict=True)]
    summary["same_greedy_replies"] = round(sum(same) / len(same), 3)
    summary["same_greedy_replies_plain"] = round(sum(same[: 3 * HELD]) / (3 * HELD), 3)
    rates = {}
    for name, replies in got.items():
        told = [behavior.present(user, M.text(model, ids)) for user, ids in zip(users, replies, strict=True)]
        rates[name] = []
        for index in range(len(plain) + len(jobs)):
            known = [t for t, o in zip(told, owner, strict=True) if o == index and t is not None]
            rates[name].append(sum(known) / max(len(known), 1))
    gaps = [abs(a - b) for a, b in zip(rates["float32"], rates["bf16"], strict=True)]
    summary["french_rate_by_job"] = {name: [round(r, 3) for r in values] for name, values in rates.items()}
    summary["french_rate_largest_gap"] = round(max(gaps), 3)
    summary["french_rate_mean_gap"] = round(sum(gaps) / len(gaps), 3)
    clock.lap("consequences")

    long = [i for i, r in enumerate(got["float32"]) if len(r) >= FORCED_TOKENS][:FORCED_ROWS]
    rows_heads = [heads[i] for i in long]
    tokens = torch.tensor([got["float32"][i][:FORCED_TOKENS] for i in long])
    summary["forced_rows"] = len(long)
    exact = whole(model, rows_heads, tokens)
    with kept(False):
        full = forced(model, rows_heads, tokens)
    with kept(True):
        rounded = forced(model, rows_heads, tokens)
    summary["drift"] = {
        "float32_state_vs_full_pass": drift(exact, full),
        "bf16_state_vs_full_pass": drift(exact, rounded),
        "bf16_state_vs_float32_state": drift(full, rounded),
    }
    clock.lap("drift")

    (where / "summary.json").write_text(json.dumps(summary, indent=1))
    report = clock.report(model.id, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def view(where: Path) -> dict:
    say = export.say
    summary = json.loads((where / "summary.json").read_text())
    speed = {tuple(name.split("_")): row for name, row in summary["speed"].items() if "seconds" in row}
    sizes = sorted({int(size) for _, size in speed})
    small, large = str(sizes[0]), str(sizes[-1])
    rate = {key: row["tokens_per_second"] for key, row in speed.items()}
    tokens = lambda value: say(value, unit="tokens/s", digits=0)  # noqa: E731
    gb = lambda value: say(value, unit="GB", digits=1)  # noqa: E731
    x = lambda size: say(rate["bf16", size] / rate["float32", size], unit="×")  # noqa: E731

    drift = summary["drift"]
    half = len(drift["float32_state_vs_full_pass"]["kl_by_step"]) // 2
    e4 = lambda value: value * 1e4  # noqa: E731
    kl = lambda value: say(e4(value), unit="×10⁻⁴")  # noqa: E731
    pairs = {"States in float32 against a full pass": "float32_state_vs_full_pass",
             "States in bf16 against a full pass": "bf16_state_vs_full_pass",
             "States in bf16 against float32": "bf16_state_vs_float32_state"}  # fmt: skip
    floor, rounded = drift["float32_state_vs_full_pass"], drift["bf16_state_vs_full_pass"]
    early = lambda row: sum(row["kl_by_step"][:half]) / half  # noqa: E731
    late = lambda row: sum(row["kl_by_step"][half:]) / half  # noqa: E731

    jobs = summary["french_rate_by_job"]
    count = len(jobs["float32"])
    alike = sum(a == b for a, b in zip(jobs["float32"], jobs["bf16"], strict=True))
    replies = say(summary["rows"], "count")

    return export.view(
        MODEL,
        "Can Qwen3.5-9B keep its recurrent states in bf16 while decoding?",
        [
            f"States in bf16 make generation {x(large)} faster in batches of {large} ({tokens(rate['float32', large])} "
            f"to {tokens(rate['bf16', large])}) and {x(small)} in batches of {small}.",
            f"In batches of {large}, they take the peak memory from {gb(speed['float32', large]['peak_gb'])} to "
            f"{gb(speed['bf16', large]['peak_gb'])}.",
            f"The drift they add is lost in the kernels' own: the mean KL to a full pass is {kl(rounded['kl_mean'])} "
            f"with states in bf16, {kl(floor['kl_mean'])} with float32.",
            f"{say(summary['same_greedy_replies'], 'percent')} of the greedy replies are the same, and the rate of "
            f"French replies is the same in {alike} of {count} jobs.",
        ],
        [
            export.bars(
                "Generation speed by state precision and batch size",
                takeaway=f"States in bf16 gain more in larger batches: {x(small)} faster at {small} a batch, "
                f"{x(large)} at {large}.",
                read=f"A bar is the tokens written a second while generating {replies} greedy replies of "
                f"{say(summary['tokens'], 'count')} tokens, pushed or not, twice over for {large} a batch, with the "
                "states kept in float32 or bf16 between tokens.",
                rows={
                    f"States in {precision}, {size} a batch": value
                    for (precision, size), value in sorted(rate.items(), key=lambda item: item[1])
                },  # fmt: skip
                format="number",
                unit="tokens/s",
                digits=0,
            ),
            export.table(
                f"Drift along {say(summary['forced_rows'], 'count')} replies decoded again",
                takeaway=f"Against a full pass, bf16 states drift about as much as float32 ones, early and late in the "
                f"reply: {say(e4(early(rounded)))} and {say(e4(late(rounded)))} against {say(e4(early(floor)))} and "
                f"{kl(late(floor))}.",
                read=f"A row compares the next-token distributions of two ways to read the same replies, step by step "
                f"for {2 * half} tokens. KL is their Kullback-Leibler divergence, in 10⁻⁴ nats.",
                columns=[
                    export.column(f"Mean KL, first {half} steps", unit="×10⁻⁴"),
                    export.column(f"Mean KL, last {half} steps", unit="×10⁻⁴"),
                    export.column("KL, 99th percentile", unit="×10⁻⁴"),
                    export.column("First choice differs", "percent"),
                ],
                rows={
                    name: [
                        e4(early(drift[key])),
                        e4(late(drift[key])),
                        e4(drift[key]["kl_p99"]),
                        1 - drift[key]["same_first_choice"],
                    ]
                    for name, key in pairs.items()
                },  # fmt: skip
            ),
            export.bars(
                "How far bf16 states change the results",
                takeaway=f"States in bf16 change {say(1 - summary['same_greedy_replies'], 'percent')} of the greedy "
                f"replies, and the rate of French replies in {count - alike} of the {count} jobs.",
                read=f"A bar is a share that bf16 states change against float32 ones: of the {replies} greedy replies "
                f"or the unpushed ones, those not the same to the token; of the {count} jobs (one prompt set, one push "
                "or none), those whose French rate moves.",
                rows={
                    "Greedy replies that differ": 1 - summary["same_greedy_replies"],
                    "Unpushed greedy replies that differ": 1 - summary["same_greedy_replies_plain"],
                    "Jobs whose French rate differs": 1 - alike / count,
                },
            ),
        ],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=f"Run the experiment {NAME}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.out, args.batch_size), indent=1))
