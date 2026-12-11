"""Runs an experiment of experiments/ on a Modal GPU and brings its results back to data/circuits.

    uv run modal run scripts/modal_run.py --experiment french_qwen35_9b --gpu L40S --batch-size 32

The GPU is named on every launch: a run costs money, so nothing is spun up by default (AGENTS.md, principle 5).
The batch size belongs to the launch too, not to the experiment: it is how many prompts the GPU takes at once, which
changes the speed and the memory and leaves the results alone up to rounding.
The launcher refuses to start from uncommitted code, so every result names the commit that made it, and appends
what the run took and an estimate of its cost to gpu.toml, then rewrites what the explorer shows (scripts/views.py).
Weights are cached in the volume neural-circuits-hf and results kept in neural-circuits-data. --engine vllm runs
the experiment in an image with vLLM instead of this project's dependencies. The judge's key comes from the Modal
secret tinker (TINKER_API_KEY), and what the judges cost is added to the run's record. What a run's stage off the GPU
wrote in data/circuits (INPUTS, the elicitation of neural_circuits.recipe) is sent to the volume before the GPU starts.
"""

import importlib
import os
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import modal
from modal.types import FileEntryType

ROOT = Path(__file__).resolve().parent.parent
REMOTE = Path("/data/circuits")
TIMEOUT = 45 * 60  # seconds a run may take before Modal stops it: the most a launch can cost
INPUTS = ("elicited.json",)  # files written off the GPU that its run reads

app = modal.App("neural-circuits")
weights = modal.Volume.from_name("neural-circuits-hf", create_if_missing=True)
results = modal.Volume.from_name("neural-circuits-data", create_if_missing=True)
tinker = modal.Secret.from_name("tinker", required_keys=["TINKER_API_KEY"])
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_sync(str(ROOT), extra_options="--no-dev --group gpu")
    # Triton's compiled and tuned kernels (Flash Linear Attention's) are kept in the weights' volume, so only the first
    # run tunes them.
    .env(
        {
            "HF_HOME": "/cache/hf",
            "TRITON_CACHE_DIR": "/cache/hf/triton",
            "TRITON_CACHE_AUTOTUNING": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("neural_circuits", "experiments", ignore=["**/__pycache__/**"])
)
# vLLM pins its own torch and transformers, so its experiments run in an image of their own, which holds vLLM and
# this project's light modules (behaviors, export) but not its dependencies (Neuron Lens).
VLLM = "vllm==0.35.0"
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(VLLM, "pyarrow", "lingua-language-detector")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_python_source("neural_circuits", "experiments", ignore=["**/__pycache__/**"])
)


def work(experiment: str, commit: str, batch_size: int) -> dict:
    os.environ["NEURAL_CIRCUITS_COMMIT"] = commit
    started = time.perf_counter()
    report = importlib.import_module(f"experiments.{experiment}").run("cuda", REMOTE, batch_size)
    report["container_seconds"] = round(time.perf_counter() - started, 1)
    weights.commit()
    results.commit()
    return report


@app.cls(image=image, volumes={"/cache/hf": weights, "/data": results}, secrets=[tinker], timeout=TIMEOUT)
class Runner:
    @modal.method()
    def run(self, experiment: str, commit: str, batch_size: int) -> dict:
        return work(experiment, commit, batch_size)


@app.cls(image=vllm_image, volumes={"/cache/hf": weights, "/data": results}, timeout=TIMEOUT)
class VllmRunner:
    @modal.method()
    def run(self, experiment: str, commit: str, batch_size: int) -> dict:
        return work(experiment, commit, batch_size)


def clean_commit() -> str:
    git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout  # noqa: E731
    if git("status", "--porcelain").strip():
        raise SystemExit("commit your changes first: a run must name the commit that made it")
    return git("rev-parse", "HEAD").strip()


def estimate(seconds: float, gpu: str, setup: dict) -> float:
    """What the run cost, in USD: its GPU, CPU and memory for the time the function ran."""
    prices, box = setup["prices"], setup["container"]
    hourly = prices[gpu] + box["cpu"] * prices["cpu_core"] + box["memory_gib"] * prices["memory_gib"]
    return round(seconds / 3600 * hourly, 3)


@app.local_entrypoint()
def main(experiment: str, gpu: str, batch_size: int, engine: str = "transformers"):
    setup = tomllib.loads((ROOT / "gpu.toml").read_text())
    if gpu not in setup["prices"]:
        raise SystemExit(f"{gpu} has no price in gpu.toml")
    commit = clean_commit()
    box = setup["container"]
    if engine not in ("transformers", "vllm"):
        raise SystemExit(f"{engine} is not an engine: transformers or vllm")
    chosen = VllmRunner if engine == "vllm" else Runner
    sized = modal.Cls.with_options(chosen, gpu=gpu, cpu=box["cpu"], memory=box["memory_gib"] * 1024)  # ty: ignore[invalid-argument-type]
    runner = sized()
    sent = [path for name in INPUTS if (path := ROOT / "data" / "circuits" / experiment / name).exists()]
    if sent:
        with results.batch_upload(force=True) as batch:
            for path in sent:
                batch.put_file(str(path), f"circuits/{experiment}/{path.name}")
    report = runner.run.remote(experiment, commit, batch_size)
    cost = estimate(report["container_seconds"], gpu, setup)

    for entry in results.listdir(f"circuits/{experiment}", recursive=True):
        if entry.type == FileEntryType.FILE:
            target = ROOT / "data" / entry.path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as file:
                for chunk in results.read_file(entry.path):
                    file.write(chunk)
    lines = [
        "",
        "[[run]]",
        f'date = "{datetime.now(UTC).date().isoformat()}"',
        f'commit = "{commit[:12]}"',
        f'experiment = "{experiment}"',
        f'model = "{report["model"]}"',
        f'gpu = "{gpu}"',
        f'device = "{report["gpu"]}"',
        f"peak_gpu_gb = {report['peak_gpu_gb']}",
        f"batch_size = {batch_size}",
        *([f'engine = "{engine}"'] if engine != "transformers" else []),
        "seconds = { " + ", ".join(f"{name} = {value}" for name, value in report["seconds"].items()) + " }",
        f"container_seconds = {report['container_seconds']}",
        f"estimated_usd = {cost}",
        *([f"judge_usd = {report['judge_usd']}"] if "judge_usd" in report else []),
    ]
    with (ROOT / "gpu.toml").open("a") as file:
        file.write("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "views.py")], check=True)
    print(
        f"{experiment} on {gpu}: {report['container_seconds']} s, about ${cost}; results in data/circuits/{experiment}"
    )
