"""PosteriorBench (Xun et al. 2026) asks for a sampler of the replies in which a model shows a rare behaviour of its
own, and scores how close it is to them. This runs the benchmark's evaluation on our ways of steering, on its
model Qwen3.5-0.8B, beside the methods its authors published.

    uv run modal run scripts/modal_run.py --experiment posteriorbench_qwen35_08b --gpu L40S --batch-size 512

A task is a prompt and a behaviour a rule reads in a reply of at most 50 tokens. The forward KL says how much of the
model's own replies showing it the sampler misses, the reverse KL how far the sampler's replies stray from them, in
nats, lower being better; a sampler under a 10% hit rate scores a fixed reply's.

Three ways are built from natural replies to the task's prompt that show the behaviour and as many that do not. The
group: the 1,000 units ranked first by their difference between the two kinds times the gradient of the first kind's
likelihood, pushed by a strength times their differences. The difference of means of the residual stream, added at
the layer where it moves those replies most. The trained vector: that difference, its direction trained to make the
first kind likelier. Each is tried at the benchmark's eight steering strengths, beside the model left alone; the
benchmark's submission rule picks one.

A budget counts every inference, as the benchmark's fine-tuning does: every draw from the model among which the
natural replies come, then reading, training, selection and tests. A run reads 256 such replies at most.
"""

from pathlib import Path

from neural_circuits import posterior

# A pilot first, to time a run before paying for the 21 tasks: a common behaviour and a rare one, built once
BENCH = posterior.Bench(name="posteriorbench_qwen35_08b", tasks=("wc_1569/em_dash", "wc_1853/goblin_mention"),
                        replicates=1)  # fmt: skip


def run(device: str, out: Path, batch_size: int, **kwargs) -> dict:
    return posterior.run(BENCH, device, out, batch_size, **kwargs)


def view(where: Path) -> dict:
    return posterior.view(BENCH, where)
