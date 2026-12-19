"""Runs the GPU part of experiments on Modal and brings their results back to data/circuits.

    uv run modal run scripts/modal_run.py --experiment sycophancy_written_qwen35_9b --gpu L40S --batch-size 192
    uv run modal run scripts/modal_run.py --experiment sycophancy_written_qwen35_9b,injection_written_qwen35_9b \
        --gpu L40S --batch-size 192

Experiments named together, with commas, run at the same time, each in its own container: launch them so, since they
wait for nothing from each other. With --containers n, an experiment whose run takes a part (i, n) of its work is
split over n containers at once, for the same GPU time and a wait n times shorter. The GPU and the batch size are
named on every launch (AGENTS.md, principle 5). The launcher refuses uncommitted code, so that every result names its
commit; it sends each experiment's elicitation and the ordinary messages to the volume first, appends what each run
took and cost to gpu.toml, then rewrites the explorer's views. A run pays only for the stages not yet in the volume;
--again finds the circuit again, and so pays for every stage after it. Weights and Triton's tuned kernels stay in the
volume neural-circuits-hf, results in neural-circuits-data; the judges' key comes from the Modal secret tinker. The
image starts from NVIDIA's CUDA toolkit, the one torch is built for, because causal-conv1d compiles its kernel when
the image is built.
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
TIMEOUT = 75 * 60  # the most a launch can cost

app = modal.App("neural-circuits")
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
    .add_local_python_source("neural_circuits", "experiments", ignore=["**/__pycache__/**"])
)


@app.cls(image=image, volumes={"/cache/hf": weights, "/data": results}, timeout=TIMEOUT,
         secrets=[modal.Secret.from_name("tinker", required_keys=["TINKER_API_KEY"])])  # fmt: skip
class Runner:
    @modal.method()
    def run(self, experiment: str, commit: str, batch_size: int, again: bool, part: tuple[int, int]) -> dict:
        os.environ["NEURAL_CIRCUITS_COMMIT"] = commit
        if again:
            (Path("/data/circuits") / experiment / "circuit.parquet").unlink(missing_ok=True)
        started = time.perf_counter()
        split = {"part": part} if part[1] > 1 else {}
        run = importlib.import_module(f"experiments.{experiment}").run
        report = run("cuda", Path("/data/circuits"), batch_size, **split)
        report["container_seconds"] = round(time.perf_counter() - started, 1)
        weights.commit()
        results.commit()
        return report


@app.local_entrypoint()
def main(experiment: str, gpu: str, batch_size: int, again: bool = False, containers: int = 1):
    setup = tomllib.loads((ROOT / "gpu.toml").read_text())
    prices, box = setup["prices"], setup["container"]
    if gpu not in prices:
        raise SystemExit(f"{gpu} has no price in gpu.toml")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout  # noqa: E731
    if git("status", "--porcelain").strip():
        raise SystemExit("commit your changes first: a run must name the commit that made it")
    commit = git("rev-parse", "HEAD").strip()
    names = [name.strip() for name in experiment.split(",")]
    for name in names:  # a name that is no experiment fails here, before a GPU starts
        importlib.import_module(f"experiments.{name}")
    sent = (*names, importlib.import_module("neural_circuits.ordinary").NAME)
    with results.batch_upload(force=True) as batch:
        for name in sent:
            if (ROOT / "data" / "circuits" / name / "elicit").exists():
                batch.put_directory(str(ROOT / "data" / "circuits" / name / "elicit"), f"circuits/{name}/elicit")
    sized = modal.Cls.with_options(Runner, gpu=gpu, cpu=box["cpu"], memory=box["memory_gib"] * 1024)  # ty: ignore[invalid-argument-type]
    calls = {name: [sized().run.spawn(name, commit, batch_size, again, (i, containers)) for i in range(containers)]
             for name in names}  # fmt: skip
    hourly = prices[gpu] + box["cpu"] * prices["cpu_core"] + box["memory_gib"] * prices["memory_gib"]
    done, failed = [], []
    for name, parts in calls.items():
        reports = []
        for call in parts:
            try:
                reports.append(call.get())
            except Exception as error:  # noqa: BLE001  the other runs are still brought back and recorded
                failed.append(f"{name}: {error!r}")
        if not reports:
            continue
        # what the containers took together: their seconds added, stage by stage, and the highest peak
        stages = {stage: round(sum(r["seconds"].get(stage, 0) for r in reports), 1) for stage in reports[0]["seconds"]}
        report = reports[0] | {"seconds": stages, "peak_gpu_gb": max(r["peak_gpu_gb"] for r in reports),
                               "container_seconds": round(sum(r["container_seconds"] for r in reports), 1)}  # fmt: skip
        cost = round(report["container_seconds"] / 3600 * hourly, 3)
        for entry in results.listdir(f"circuits/{name}", recursive=True):
            if entry.type == FileEntryType.FILE:
                target = ROOT / "data" / entry.path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as file:
                    for chunk in results.read_file(entry.path):
                        file.write(chunk)
        seconds = ", ".join(f"{stage} = {value}" for stage, value in report["seconds"].items())
        lines = ["", "[[run]]", f'date = "{datetime.now(UTC).date().isoformat()}"', f'commit = "{commit[:12]}"',
                 f'experiment = "{name}"', f'model = "{report["model"]}"', f'gpu = "{gpu}"',
                 f'device = "{report["gpu"]}"', f"peak_gpu_gb = {report['peak_gpu_gb']}", f"batch_size = {batch_size}",
                 f"seconds = {{ {seconds} }}", f"container_seconds = {report['container_seconds']}",
                 f"estimated_usd = {cost}", f"judge_usd = {report['judge_usd']}",
                 *([f"containers = {len(reports)}"] if containers > 1 else [])]  # fmt: skip
        with (ROOT / "gpu.toml").open("a") as file:
            file.write("\n".join(lines) + "\n")
        done.append(name)
        print(f"{name} on {gpu}: {report['container_seconds']} s, about ${cost}; results in data/circuits/{name}")
    if done:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "views.py"), *done], check=True)
    if failed:
        raise SystemExit("\n".join(failed))
