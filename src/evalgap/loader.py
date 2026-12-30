"""Find and load the files that lm-evaluation-harness writes.

lm-eval (0.4.x) writes, under ``--output_path``::

    <output_path>/<model_name_sanitized>/results_<timestamp>.json
    <output_path>/<model_name_sanitized>/samples_<task>_<timestamp>.jsonl   (with --log_samples)

``load_run`` accepts any of: a results file, the model folder, or the output_path
folder above it. Older releases wrote ``results.json`` and ``samples_<task>.json``
(a JSON list); those load too.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?)")


class LoadError(Exception):
    """Raised when a path does not hold a usable lm-eval run."""


@dataclass
class Run:
    """One lm-eval run: the aggregated results plus per-item samples if logged."""

    path: Path
    results: dict[str, Any]
    # task name -> list of sample rows (one row per doc per filter in lm-eval >= 0.4.3)
    samples: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return str(self.path)

    @property
    def tasks(self) -> list[str]:
        return sorted(self.results.get("results", {}).keys())

    @property
    def config(self) -> dict[str, Any]:
        return self.results.get("config") or {}

    @property
    def model_name(self) -> str:
        name = self.results.get("model_name")
        if name:
            return str(name)
        args = self.config.get("model_args")
        if isinstance(args, dict):
            return str(args.get("pretrained") or args.get("model") or "")
        if isinstance(args, str):
            for part in args.split(","):
                key, _, value = part.partition("=")
                if key.strip() in ("pretrained", "model"):
                    return value.strip()
        return str(self.config.get("model") or "")


def _timestamp(path: Path) -> str:
    m = _TS_RE.search(path.name)
    return m.group(1) if m else ""


def _find_results_file(path: Path, pick: str | None) -> Path:
    candidates = sorted(
        p for p in path.rglob("results*.json") if p.is_file() and p.name.startswith("results")
    )
    if pick:
        candidates = [p for p in candidates if pick in str(p)]
    if not candidates:
        hint = f" matching {pick!r}" if pick else ""
        raise LoadError(f"no lm-eval results file{hint} under {path}")
    folders = {p.parent for p in candidates}
    if len(folders) > 1:
        listing = "\n  ".join(str(p) for p in candidates)
        raise LoadError(
            f"{path} holds runs for more than one model; point at one folder or file, "
            f"or pass --pick:\n  {listing}"
        )
    # Newest first by the timestamp lm-eval puts in the file name.
    return max(candidates, key=lambda p: (_timestamp(p), p.name))


def _read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise LoadError(f"{path} is not valid JSON: {exc}") from exc


def _read_samples_file(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".json":
        data = _read_json(path)
        if not isinstance(data, list):
            raise LoadError(f"{path}: expected a JSON list of samples")
        return data
    rows = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise LoadError(f"{path}:{lineno} is not valid JSON: {exc}") from exc
    return rows


def _match_samples(results_file: Path, tasks: list[str]) -> dict[str, Path]:
    """Map task name -> samples file written alongside ``results_file``."""
    ts = _timestamp(results_file)
    found: dict[str, Path] = {}
    # Longest task names first so "mmlu_high_school" is not claimed by "mmlu".
    for task in sorted(tasks, key=len, reverse=True):
        for ext in (".jsonl", ".json"):
            name = f"samples_{task}_{ts}{ext}" if ts else f"samples_{task}{ext}"
            candidate = results_file.parent / name
            if candidate.is_file() and candidate not in found.values():
                found[task] = candidate
                break
    return found


def load_run(path: str | Path, pick: str | None = None) -> Run:
    """Load an lm-eval run from a results file or a folder that contains one."""
    path = Path(path)
    if not path.exists():
        raise LoadError(f"{path} does not exist")
    results_file = path if path.is_file() else _find_results_file(path, pick)
    results = _read_json(results_file)
    if not isinstance(results, dict) or "results" not in results:
        raise LoadError(f"{results_file} does not look like an lm-eval results file")

    run = Run(path=results_file, results=results)

    embedded = results.get("samples")
    if isinstance(embedded, dict) and embedded:
        run.samples = {k: list(v) for k, v in embedded.items()}
    else:
        tasks = list(results.get("results", {}).keys())
        for task, sample_path in _match_samples(results_file, tasks).items():
            run.samples[task] = _read_samples_file(sample_path)

    if not run.samples:
        run.notes.append(
            "no per-item samples found (run lm_eval with --log_samples to get item-level analysis)"
        )
    return run
