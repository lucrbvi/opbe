"""Writes what the explorer in web/ shows of every experiment under data/circuits: a view.json beside each one's
results, then index.json listing them, newest run first. No GPU: each experiment's view(where) reads what its run
wrote, and Neuron Lens's labels come from the Hub. The launcher runs this after bringing a run's results back.

    uv run python scripts/views.py
"""

import importlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuron_lens import arch  # noqa: E402

DATA = ROOT / "data" / "circuits"


def about(doc: str) -> tuple[str, list[str]]:
    """The docstring's first paragraph, and the ones after it without the commands."""
    paragraphs = [" ".join(line.strip() for line in block.splitlines()) for block in doc.strip().split("\n\n")]
    return paragraphs[0], [p for p in paragraphs[1:] if p and not p.startswith(("uv run", "python "))]


def legacy(where: Path) -> dict:
    """The whole circuit page that run.py's experiments write."""
    circuit = json.loads((where / "circuit.json").read_text())
    return {"model": circuit["model"], "sections": [{"kind": "circuit", "title": "Circuit"}]}


def write(root: Path = DATA) -> None:
    runs = tomllib.loads((ROOT / "gpu.toml").read_text()).get("run", [])
    entries = []
    for where in sorted(path for path in root.iterdir() if path.is_dir()):
        try:
            module = importlib.import_module(f"experiments.{where.name}")
        except ModuleNotFoundError:
            continue
        shown: dict
        if hasattr(module, "view"):
            shown = module.view(where)
        elif (where / "circuit.json").exists():
            shown = legacy(where)
        else:
            shown = {"model": getattr(module, "MODEL", None), "sections": []}
        title, paragraphs = about(module.__doc__ or where.name)
        mine = [(i, run) for i, run in enumerate(runs) if run["experiment"] == where.name]
        order, last = mine[-1] if mine else (-1, None)
        run = last and {key: last[key] for key in ("date", "commit", "gpu", "batch_size", "container_seconds",
                                                    "estimated_usd")}  # fmt: skip
        model = shown["model"]
        view = {"name": where.name, "title": title, "about": paragraphs, "run": run,
                "slug": arch.stem(model) if model else None, **shown}  # fmt: skip
        (where / "view.json").write_text(json.dumps(view, ensure_ascii=False))
        kinds = [section["kind"] for section in shown["sections"]]
        entries.append((order, {"name": where.name, "title": title, "model": model, "run": run, "kinds": kinds}))
        print(f"{where.name}: {', '.join(kinds) or 'about only'}", flush=True)
    entries.sort(key=lambda entry: -entry[0])
    (root / "index.json").write_text(json.dumps([entry for _, entry in entries], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    write()
