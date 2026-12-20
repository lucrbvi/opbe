"""Writes what the explorer in web/ shows of every experiment under data/circuits: a view.json beside each one's
results, then index.json listing them, newest run first. No GPU: each experiment's view(where) reads what its run
wrote, and Neuron Lens's labels come from the Hub. A view that export.problems() turns down is not written, and the
script fails. The launcher runs this after bringing a run's results back; name experiments to rewrite only theirs.

    uv run python scripts/views.py
    uv run python scripts/views.py judge_sycophancy
"""

import importlib
import json
import sys
import tomllib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuron_lens import arch  # noqa: E402

from grna import experiment, export  # noqa: E402

DATA = ROOT / "data" / "circuits"


def method(doc: str) -> list[str]:
    """The docstring's paragraphs, without the commands: what the experiment runs and why."""
    paragraphs = [" ".join(line.strip() for line in block.splitlines()) for block in doc.strip().split("\n\n")]
    return [p for p in paragraphs if p and not p.startswith(("uv run", "python "))]


def written(where: Path) -> float:
    """When the run wrote its results: the newest of its files, the view aside."""
    return max((path.stat().st_mtime for path in where.iterdir() if path.name != "view.json"), default=0.0)


def described(module) -> list[str]:
    """An experiment's method: its own docstring, then that of what it shares with others, the behaviours' experiment
    or the module it names LIBRARY, as the ablations of a behaviour do."""
    library = experiment if hasattr(module, "BEHAVIOR") else getattr(module, "LIBRARY", None)
    return method(module.__doc__ or "") + (method(library.__doc__ or "") if library is not None else [])


def build(where: Path, runs: list[dict]) -> dict:
    """The view of an experiment, dated by its last run in gpu.toml or, for a run off Modal, by its files."""
    module = importlib.import_module(f"experiments.{where.name}")
    shown = module.view(where)
    mine = [run for run in runs if run["experiment"] == where.name]
    run = mine[-1] if mine else None
    keys = ("date", "commit", "gpu", "batch_size", "container_seconds", "estimated_usd")
    date = run["date"] if run else datetime.fromtimestamp(written(where)).date().isoformat()
    model = shown["model"]
    return {"name": where.name, "date": date, "method": described(module),
            "run": run and {key: run[key] for key in keys}, "slug": arch.stem(model) if model else None,
            **shown}  # fmt: skip


def index() -> None:
    """Every view.json that holds, the newest first: by date, then by when the run wrote its results."""
    entries = []
    for path in DATA.glob("*/view.json"):
        if not (ROOT / "experiments" / f"{path.parent.name}.py").exists():
            continue
        shown = json.loads(path.read_text())
        if export.problems(shown) or "date" not in shown:
            continue
        kinds = list(dict.fromkeys(section["kind"] for section in shown["sections"]))
        keys = ("name", "date", "question", "findings", "model", "run")
        entries.append(({key: shown[key] for key in keys} | {"kinds": kinds}, written(path.parent)))
    entries.sort(key=lambda entry: (entry[0]["date"], entry[1]), reverse=True)
    (DATA / "index.json").write_text(json.dumps([entry for entry, _ in entries], indent=1, ensure_ascii=False))


def write(names: list[str]) -> bool:
    runs = tomllib.loads((ROOT / "gpu.toml").read_text()).get("run", [])
    healthy = True
    for where in sorted(path for path in DATA.iterdir() if path.is_dir() and (not names or path.name in names)):
        if not (ROOT / "experiments" / f"{where.name}.py").exists():
            continue
        shown = build(where, runs)
        found = export.problems(shown)
        if found:
            healthy = False
            print(f"{where.name}: not written", *(f"  {problem}" for problem in found), sep="\n", flush=True)
            continue
        (where / "view.json").write_text(json.dumps(shown, ensure_ascii=False))
        print(f"{where.name}: {', '.join(section['kind'] for section in shown['sections'])}", flush=True)
    index()
    return healthy


if __name__ == "__main__":
    sys.exit(0 if write(sys.argv[1:]) else 1)
