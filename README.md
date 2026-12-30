# OPBE

Code for [On-Policy Behavior Elicitation](https://lucrbvi.com/blog/behaviors/).

LLMs write prompts that bring out a behavior in a model, judges label its answers, and the answers give a steering vector.

## Usage

You need [uv](https://docs.astral.sh/uv/), `TINKER_API_KEY` and `OPENROUTER_API_KEY` in a `.env` file, and a [Modal](https://modal.com) account with the OpenRouter key in a secret named `openrouter`.

```sh
# Write the prompts and judge the answers
uv run python experiments/sycophancy_written_qwen35_9b.py

# Make the vectors
uv run python experiments/sweep_sycophancy_qwen35_9b.py
uv run modal run scripts/modal_run.py --gpu L40S --batch-size 320 --minutes 180 --experiment sweep_sycophancy_qwen35_9b

# Compare them with off-policy vectors
uv run python experiments/origin_sycophancy_qwen35_9b.py
uv run modal run scripts/modal_run.py --gpu L40S --batch-size 320 --experiment origin_sycophancy_qwen35_9b
```

These runs cost money. `gpu.toml` says how much each one took.
