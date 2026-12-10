"""One experiment from end to end: find a behaviour's circuit, test it on held-out prompts, write what the explorer
shows. An experiment is a script in experiments/ that fixes every setting, so that what was run is in the repository;
the directory it writes takes its name. The launcher calls its run(device, out, batch_size), which returns a report.

    python experiments/french_qwen35_9b.py --device cuda
"""

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch

from neural_circuits import export
from neural_circuits import model as M
from neural_circuits.behaviors import BEHAVIORS
from neural_circuits.circuit import find
from neural_circuits.evaluate import evaluate

OUT = Path(__file__).resolve().parent.parent / "data" / "circuits"


@dataclass(frozen=True)
class Experiment:
    """find prompts give the circuit and the next held ones test it. ks are the sizes tested, k the size the
    monitor and the traces use. traces prompts of each set are traced token by token, watching the first watch
    units; listed units go to the explorer with their labels."""

    name: str
    behavior: str
    model: str
    find: int = 32
    held: int = 24
    max_new_tokens: int = 24
    ks: tuple[int, ...] = (10, 100, 1000, 10000)
    k: int = 1000
    batch_size: int = 8
    traces: int = 4
    watch: int = 32
    listed: int = 2000
    seed: int = 0


def commit() -> str | None:
    """The repository's commit, or the one the launcher passed along where there is no repository."""
    if "NEURAL_CIRCUITS_COMMIT" in os.environ:
        return os.environ["NEURAL_CIRCUITS_COMMIT"]
    got = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
    return got.stdout.strip() or None


class Clock:
    """Times the phases of a run and makes its report: where the time went, on what hardware."""

    def __init__(self, name: str):
        self.name, self.seconds, self.mark = name, {}, time.perf_counter()

    def lap(self, phase: str) -> None:
        now = time.perf_counter()
        self.seconds[phase], self.mark = round(now - self.mark, 1), now
        print(f"{self.name}: {phase} took {self.seconds[phase]} s", flush=True)

    def report(self, model: str, device: str) -> dict:
        gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None
        return {"experiment": self.name, "model": model, "device": device, "gpu": gpu, "peak_gpu_gb": peak,
                "seconds": self.seconds}  # fmt: skip


def run(experiment: Experiment, device: str, out: Path = OUT, model: M.Model | None = None, labelled: bool = True):
    """Runs the experiment and returns its report."""
    behavior = BEHAVIORS[experiment.behavior]()
    if len(behavior.prompts) < experiment.find + experiment.held:
        raise ValueError(f"{behavior.name} has {len(behavior.prompts)} prompts, fewer than find + held")
    found = behavior.prompts[: experiment.find]
    held = behavior.prompts[experiment.find : experiment.find + experiment.held]
    where = out / experiment.name
    where.mkdir(parents=True, exist_ok=True)
    clock = Clock(experiment.name)

    model = model or M.load(experiment.model, device)
    clock.lap("load")

    circuits, record = find(model, behavior, found, experiment.max_new_tokens, experiment.batch_size)
    circuit = circuits["reply"]
    circuit.info |= {"experiment": asdict(experiment), "commit": commit()}
    circuit.save(where / "circuit.parquet")
    (where / "find.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
    clock.lap("find")

    result = evaluate(model, behavior, circuit, held, experiment.ks, experiment.k,
                      experiment.max_new_tokens, experiment.batch_size, experiment.seed)  # fmt: skip
    (where / "eval.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    clock.lap("evaluate")

    traced = {"on": held[: experiment.traces], "off": held[: experiment.traces],
              "natural": behavior.natural[: experiment.traces]}  # fmt: skip
    shown = export.traces(model, behavior, circuit, experiment.k, traced, experiment.watch,
                          experiment.max_new_tokens, experiment.batch_size)  # fmt: skip
    (where / "traces.json").write_text(json.dumps(shown, ensure_ascii=False))
    info = {"name": experiment.name, "k": experiment.k, "experiment": asdict(experiment), "commit": commit(),
            "created": datetime.now(UTC).isoformat(timespec="seconds"), "pairs": circuit.info["pairs"]}  # fmt: skip
    summary = export.summary(model, behavior, circuit, experiment.listed, labelled, info)
    (where / "circuit.json").write_text(json.dumps(summary, ensure_ascii=False))
    (where / "ranks.bin").write_bytes(export.ranks(circuit))
    export.write_index(out)
    clock.lap("export")

    report = clock.report(experiment.model, device)
    (where / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main(experiment: Experiment) -> None:
    parser = argparse.ArgumentParser(description=f"Run the experiment {experiment.name}.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(run(experiment, args.device, args.out), indent=1))
