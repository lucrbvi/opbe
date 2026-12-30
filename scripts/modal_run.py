"""Runs the GPU part of experiments on Modal and brings their results back to data/circuits.

    uv run modal run scripts/modal_run.py --experiment sweep_sycophancy_qwen35_9b --gpu L40S --batch-size 192
    uv run modal run scripts/modal_run.py --experiment sweep_sycophancy_qwen35_9b,sweep_injection_qwen35_9b \
        --gpu L40S --batch-size 192
    uv run modal run --detach scripts/modal_run.py --experiment sweep_sycophancy_qwen35_9b --gpu L40S \
        --batch-size 320 --minutes 180
    uv run modal run scripts/modal_run.py --experiment sweep_sycophancy_qwen35_9b --gpu L40S --batch-size 320 --fetch

Experiments named together, with commas, run at the same time, each in its own container: launch them so, since they
wait for nothing from each other. The GPU and the batch size are named on every launch (AGENTS.md, principle 5);
--memory and --minutes give a container more than gpu.toml's memory and than TIMEOUT, for a model whose weights or
whose run need it. The launcher refuses uncommitted code, so that every result names its commit; it sends each
experiment's elicitation, or that of the behaviour it reads, and the ordinary messages to the volume first, appends
what each run took and cost to gpu.toml, then prints the runs' results with scripts/results.py. A run pays only for the
stages not yet in the volume. A run longer than its launcher lives is launched with modal run --detach, and --fetch,
with the same --gpu and --memory, then brings its results back and records them from the report it left in the volume,
without a GPU. Weights and Triton's tuned kernels stay in the volume neural-circuits-hf, results in
neural-circuits-data; the judges' key comes from the Modal secret openrouter.
The image starts from NVIDIA's CUDA toolkit, the one torch is built for, because causal-conv1d compiles its kernel when
the image is built.
"""

import importlib
import json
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
TIMEOUT = 75 * 60  # the most a launch can cost, unless it names its minutes

app = modal.App("opbe")
weights = modal.Volume.from_name("neural-circuits-hf", create_if_missing=True)
results = modal.Volume.from_name("neural-circuits-data", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "clang")
    .env({"CAUSAL_CONV1D_FORCE_BUILD": "TRUE"})
    .uv_sync(str(ROOT), extra_options="--no-dev --group gpu")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "TRITON_CACHE_DIR": "/cache/hf/triton",
            "TRITON_CACHE_AUTOTUNING": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )  # fmt: skip
    .add_local_python_source("opbe", "experiments", ignore=["**/__pycache__/**"])
)


@app.cls(image=image, volumes={"/cache/hf": weights, "/data": results}, timeout=TIMEOUT,
         secrets=[modal.Secret.from_name("openrouter", required_keys=["OPENROUTER_API_KEY"])])  # fmt: skip
class Runner:
    @modal.method()
    def run(self, experiment: str, commit: str, batch_size: int) -> dict:
        os.environ["OPBE_COMMIT"] = commit
        started = time.perf_counter()
        where = Path("/data/circuits")
        try:
            report = importlib.import_module(f"experiments.{experiment}").run("cuda", where, batch_size)
            report |= {"container_seconds": round(time.perf_counter() - started, 1), "commit": commit,
                       "batch_size": batch_size}  # fmt: skip
            (where / experiment / "report.json").write_text(json.dumps(report, indent=1))  # what --fetch reads
        finally:  # a run that fails keeps the stages it wrote
            weights.commit()
            results.commit()
        return report


def spawned(names: list[str], gpu: str, box: dict, batch_size: int, minutes: int) -> dict:
    """The runs started, one container an experiment, once the code is committed and the elicitations are sent."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout  # noqa: E731
    if git("status", "--porcelain").strip():
        raise SystemExit("commit your changes first: a run must name the commit that made it")
    commit = git("rev-parse", "HEAD").strip()
    # a name that is no experiment fails here, before a GPU starts
    modules = [importlib.import_module(f"experiments.{name}") for name in names]
    if idle := [name for name, m in zip(names, modules, strict=True) if not hasattr(m, "run")]:
        raise SystemExit(f"nothing to run on a GPU in {', '.join(idle)}")
    studied = [m.SOURCE.EXPERIMENT for m in modules]  # the elicitation an experiment reads is its SOURCE's
    ordinary = importlib.import_module("opbe.ordinary")  # each model's replies to the ordinary messages
    sent = {*names, *(e.name for e in studied), *(ordinary.named(e.model, e.system) for e in studied)}
    with results.batch_upload(force=True) as batch:
        for name in sent:
            if (ROOT / "data" / "circuits" / name / "elicit").exists():
                batch.put_directory(str(ROOT / "data" / "circuits" / name / "elicit"), f"circuits/{name}/elicit")
    sized = modal.Cls.with_options(Runner, gpu=gpu, cpu=box["cpu"], memory=box["memory_gib"] * 1024,  # ty: ignore[invalid-argument-type]
                                   timeout=minutes * 60 or TIMEOUT)  # fmt: skip
    return {name: sized().run.spawn(name, commit, batch_size) for name in names}


@app.local_entrypoint()
def main(experiment: str, gpu: str, batch_size: int, memory: int = 0, minutes: int = 0,
         fetch: bool = False):  # fmt: skip
    setup = tomllib.loads((ROOT / "gpu.toml").read_text())
    prices, box = setup["prices"], setup["container"] | ({"memory_gib": memory} if memory else {})
    if gpu not in prices:
        raise SystemExit(f"{gpu} has no price in gpu.toml")
    names = [name.strip() for name in experiment.split(",")]
    calls = {} if fetch else spawned(names, gpu, box, batch_size, minutes)
    hourly = prices[gpu] + box["cpu"] * prices["cpu_core"] + box["memory_gib"] * prices["memory_gib"]
    done, failed = [], []
    for name in names:
        try:
            left = f"circuits/{name}/report.json"
            report = calls[name].get() if calls else json.loads(b"".join(results.read_file(left)))
        except Exception as error:  # noqa: BLE001  the other runs are still brought back and recorded
            failed.append(f"{name}: {error!r}")
            continue
        cost = round(report["container_seconds"] / 3600 * hourly, 3)
        for entry in results.listdir(f"circuits/{name}", recursive=True):
            if entry.type == FileEntryType.FILE:
                target = ROOT / "data" / entry.path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as file:
                    for chunk in results.read_file(entry.path):
                        file.write(chunk)
        seconds = ", ".join(f"{stage} = {value}" for stage, value in report["seconds"].items())
        lines = ["", "[[run]]", f'date = "{datetime.now(UTC).date().isoformat()}"',
                 f'commit = "{report["commit"][:12]}"', f'experiment = "{name}"', f'model = "{report["model"]}"',
                 f'gpu = "{gpu}"', f'device = "{report["gpu"]}"', f"peak_gpu_gb = {report['peak_gpu_gb']}",
                 f"batch_size = {report['batch_size']}",
                 f"seconds = {{ {seconds} }}", f"container_seconds = {report['container_seconds']}",
                 f"estimated_usd = {cost}", f"judge_usd = {report['judge_usd']}"]  # fmt: skip
        with (ROOT / "gpu.toml").open("a") as file:
            file.write("\n".join(lines) + "\n")
        done.append(name)
        print(f"{name} on {gpu}: {report['container_seconds']} s, about ${cost}; results in data/circuits/{name}")
    if done:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "results.py"), *done], check=True)
    if failed:
        raise SystemExit("\n".join(failed))
