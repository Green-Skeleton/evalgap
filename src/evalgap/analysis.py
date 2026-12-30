"""Turn the raw comparisons into findings a person can act on."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .loader import Run
from .protocol import HIGH, LOW, MEDIUM, Difference, compare_protocols, shared_tasks
from .samples import FilterComparison, compare_samples, parse_failure_rates

SEVERITY_ORDER = {HIGH: 0, MEDIUM: 1, LOW: 2, "info": 3}

# Words in a model name that usually mean it was tuned to chat.
_CHAT_MODEL_RE = re.compile(r"(instruct|chat|-it\b|_it\b|-sft|-dpo|-rlhf|assistant|-rl\b)", re.IGNORECASE)


@dataclass
class Finding:
    severity: str
    title: str
    detail: str = ""
    example: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"severity": self.severity, "title": self.title, "detail": self.detail,
                "example": self.example}


@dataclass
class ScoreRow:
    task: str
    metric: str
    filter: str
    a: float | None
    b: float | None = None

    @property
    def delta(self) -> float | None:
        if isinstance(self.a, (int, float)) and isinstance(self.b, (int, float)):
            return self.b - self.a
        return None

    def as_dict(self) -> dict[str, Any]:
        return {"task": self.task, "metric": self.metric, "filter": self.filter,
                "a": self.a, "b": self.b, "delta": self.delta}


def _scores(run: Run) -> dict[tuple, float]:
    out = {}
    for task, metrics in run.results.get("results", {}).items():
        for key, value in metrics.items():
            if "," not in key or "_stderr" in key or not isinstance(value, (int, float)):
                continue
            if isinstance(value, bool):
                continue
            metric, _, filt = key.partition(",")
            out[(task, metric, filt)] = float(value)
    return out


def _pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100.0 * n / d:.0f}%)" if d else "0/0"


def _pts(x: float) -> str:
    return f"{100 * x:+.1f} pts"


def _fmt_value(v: Any, width: int = 70) -> str:
    s = str(v)
    return s if len(s) <= width else s[: width - 3] + "..."


@dataclass
class DiffReport:
    a: Run
    b: Run
    scores: list[ScoreRow]
    differences: list[Difference]
    items: list[FilterComparison]
    findings: list[Finding]
    tasks_only_a: list[str]
    tasks_only_b: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_a": str(self.a.path),
            "run_b": str(self.b.path),
            "scores": [s.as_dict() for s in self.scores],
            "findings": [f.as_dict() for f in self.findings],
            "differences": [d.as_dict() for d in self.differences],
            "items": [c.as_dict() for c in self.items],
            "tasks_only_in_a": self.tasks_only_a,
            "tasks_only_in_b": self.tasks_only_b,
            "notes": {"a": self.a.notes, "b": self.b.notes},
        }


def diff_runs(a: Run, b: Run, metric: str | None = None, alpha: float = 0.05) -> DiffReport:
    tasks = shared_tasks(a, b)
    sa, sb = _scores(a), _scores(b)
    scores = [ScoreRow(t, m, f, sa.get((t, m, f)), sb.get((t, m, f)))
              for (t, m, f) in sorted(set(sa) | set(sb)) if t in tasks]
    differences = compare_protocols(a, b, tasks)
    items = compare_samples(a.samples, b.samples, metric)
    findings = _explain(differences, items, alpha, a, b)
    return DiffReport(a, b, scores, differences, items, findings,
                      sorted(set(a.tasks) - set(b.tasks)), sorted(set(b.tasks) - set(a.tasks)))


def _explain(differences: list[Difference], items: list[FilterComparison], alpha: float,
             a: Run, b: Run) -> list[Finding]:
    findings: list[Finding] = []
    high = [d for d in differences if d.impact == HIGH and d.key != "task_hash"]
    medium = [d for d in differences if d.impact == MEDIUM]

    prompt_reported = set()
    for c in items:
        where = f"{c.task} [{c.filter}]"
        if c.only_a or c.only_b:
            findings.append(Finding(
                HIGH, f"{where}: the runs scored different items",
                f"{c.shared} items are in both runs, {c.only_a} only in A, {c.only_b} only in B. "
                "Scores over different items are not comparable; evalgap compares the shared ones."))

        n = c.shared
        fail_gap = (c.parse_fail_b - c.parse_fail_a) / n if n else 0.0
        if n and abs(fail_gap) >= 0.05:
            worse = "B" if fail_gap > 0 else "A"
            fw, fo = (c.parse_fail_b, c.parse_fail_a) if worse == "B" else (c.parse_fail_a,
                                                                               c.parse_fail_b)
            lost = c.a_only_right if worse == "B" else c.b_only_right
            explained = ""
            if c.binary and lost and c.delta is not None and (
                    (worse == "B") == (c.delta < 0)):
                explained = (f" That accounts for {c.losses_from_parse} of the {lost} items "
                             f"run {worse} got wrong that the other run got right.")
            ex = []
            if c.example_parse_failure:
                e = c.example_parse_failure
                resp = e["response"].strip().splitlines()[-4:] or ["(empty response)"]
                ex = [f"run {e['run']}, doc {e['doc_id']}, end of response:",
                      *("  " + line for line in resp),
                      "end of gold answer:",
                      *("  " + line for line in e["target"].strip().splitlines()[-2:])]
            findings.append(Finding(
                HIGH, f"{where}: run {worse}'s answers could not be parsed",
                f"The answer extractor found nothing in {_pct(fw, n)} of run {worse}'s responses "
                f"(the other run: {_pct(fo, n)}). These count as wrong even when the reasoning "
                f"is right, so check the answer format, the stop strings and max_gen_toks."
                + explained, ex))

        if c.prompts_differ and c.task in prompt_reported:
            pass
        elif c.prompts_differ:
            prompt_reported.add(c.task)
            causes = sorted({d.key for d in high if d.scope in ("run", c.task)
                             and d.key not in ("model_name",)})
            why = ("Settings that change prompts and differ here: " + ", ".join(causes) + "."
                   if causes else "No recorded setting explains it; the dataset, the task code "
                   "or the lm-eval version may differ.")
            lost_note = ""
            if c.binary and c.delta:
                lost = c.a_only_right if c.delta < 0 else c.b_only_right
                if lost:
                    lost_note = (f" {c.losses_with_prompt_change} of the {lost} items the lower "
                                 "run lost had a changed prompt.")
            findings.append(Finding(
                HIGH, f"{c.task}: the model saw different prompts",
                f"Prompts differ on {_pct(c.prompts_differ, n)} shared items. {why}{lost_note}",
                c.example_prompt_diff))
        elif (n and c.binary and (c.a_only_right or c.b_only_right)
              and c.losses_from_parse < max(c.a_only_right, c.b_only_right)):
            backend = sorted({d.key for d in differences
                              if d.impact in (HIGH, MEDIUM) and d.scope == "run"})
            findings.append(Finding(
                MEDIUM, f"{where}: same prompts, different answers",
                f"Every prompt matches, yet {c.a_only_right + c.b_only_right} answers changed "
                "correctness. The cause is in the model or how it ran"
                + (": " + ", ".join(backend) + "." if backend else
                   " (weights, precision, backend, batch padding or sampling).")))

        if c.binary and c.p_value is not None and n:
            flips = c.a_only_right + c.b_only_right
            gap = _pts(c.delta or 0.0)
            on = f" on the {n} shared items" if (c.only_a or c.only_b) else ""
            if flips and not c.delta:
                findings.append(Finding(
                    "info", f"{where}: same score{on}, but {flips} answers changed",
                    f"{c.b_only_right} items improved and {c.a_only_right} got worse, which "
                    "cancel out."))
                continue
            gap = gap + on
            if c.p_value < alpha:
                findings.append(Finding(
                    "info", f"{where}: the {gap} gap is larger than chance",
                    f"{c.b_only_right} items improved and {c.a_only_right} got worse "
                    f"(exact McNemar p={c.p_value:.3g}, {n} paired items)."))
            elif flips:
                findings.append(Finding(
                    "info", f"{where}: the {gap} gap could be chance",
                    f"{c.b_only_right} items improved and {c.a_only_right} got worse "
                    f"(exact McNemar p={c.p_value:.3g}, {n} paired items). More items would "
                    "be needed to tell."))

    if not items:
        notes = [n for n in a.notes + b.notes]
        if notes:
            findings.append(Finding("info", "no item-level comparison", notes[0]))

    if high and not items:
        findings.append(Finding(
            HIGH,
            f"{len(high)} high-impact setting(s) differ",
            "; ".join(f"{d.key} ({d.scope}): {_fmt_value(d.a, 30)} -> {_fmt_value(d.b, 30)}"
                      for d in high[:6]) + ("; ..." if len(high) > 6 else "")))
    elif medium and not items:
        findings.append(Finding(
            LOW, f"{len(medium)} medium-impact setting(s) differ",
            "; ".join(f"{d.key}: {_fmt_value(d.a, 30)} -> {_fmt_value(d.b, 30)}"
                      for d in medium[:6])))
    findings = _merge_filters(findings)
    findings.sort(key=lambda f: SEVERITY_ORDER[f.severity])
    return findings


_FILTER_RE = re.compile(r"^(?P<task>[^\[]+?) \[(?P<filter>[^\]]+)\]:")


def _merge_filters(findings: list[Finding]) -> list[Finding]:
    """Fold "task [strict]: X" and "task [flexible]: X" into one finding when the rest of
    the finding is identical, so one cause isn't reported once per filter."""
    merged: list[Finding] = []
    seen: dict[tuple, int] = {}
    for f in findings:
        m = _FILTER_RE.match(f.title)
        if not m:
            merged.append(f)
            continue
        rest = f.title[m.end():]
        key = (f.severity, m.group("task"), rest, f.detail, tuple(f.example))
        if key in seen:
            prev = merged[seen[key]]
            pm = _FILTER_RE.match(prev.title)
            filters = pm.group("filter") + ", " + m.group("filter")
            prev.title = f"{m.group('task')} [{filters}]:{rest}"
            continue
        seen[key] = len(merged)
        merged.append(f)
    return merged


# ---------------------------------------------------------------------------
# Single-run audit


@dataclass
class AuditReport:
    run: Run
    scores: list[ScoreRow]
    findings: list[Finding]

    def as_dict(self) -> dict[str, Any]:
        return {"run": str(self.run.path), "scores": [s.as_dict() for s in self.scores],
                "findings": [f.as_dict() for f in self.findings], "notes": self.run.notes}


def audit_run(run: Run) -> AuditReport:
    res = run.results
    findings: list[Finding] = []
    scores = [ScoreRow(t, m, f, v) for (t, m, f), v in sorted(_scores(run).items())]

    model = run.model_name
    chat = bool(res.get("chat_template"))
    if model and _CHAT_MODEL_RE.search(model) and not chat and res.get("chat_template") is None:
        findings.append(Finding(
            MEDIUM, "chat-tuned model scored without its chat template",
            f"{model} looks instruction-tuned, but prompts were sent as plain text. Model cards "
            "usually report scores with --apply_chat_template; plain prompts can score much "
            "lower or higher."))

    limit = run.config.get("limit")
    for task, counts in res.get("n-samples", {}).items():
        if isinstance(counts, dict) and counts.get("effective", 0) < counts.get("original", 0):
            findings.append(Finding(
                MEDIUM, f"{task}: only {counts['effective']} of {counts['original']} items scored",
                f"--limit {limit} was set, so this score is not comparable to full-dataset "
                "numbers in papers or leaderboards."))

    by_filter: dict[str, dict[str, float]] = {}
    for (task, metric, filt), v in _scores(run).items():
        by_filter.setdefault(f"{task}|{metric}", {})[filt] = v
    for key, filters in by_filter.items():
        if len(filters) > 1:
            hi, lo = max(filters.items(), key=lambda x: x[1]), min(filters.items(),
                                                                    key=lambda x: x[1])
            if hi[1] - lo[1] >= 0.10:
                task, metric = key.split("|")
                rates = parse_failure_rates(run.samples.get(task, []))
                lo_fails = rates.get(lo[0], (0, 0, 0))[1]
                hi_fails = rates.get(hi[0], (0, 0, 0))[1]
                if not rates:
                    why = ("The filters pull different answers out of the same responses; "
                           "rerun with --log_samples to see which.")
                elif lo_fails > hi_fails:
                    why = (f"'{lo[0]}' found no answer in {lo_fails} responses, so the model's "
                           "answers are often not in the format it expects.")
                else:
                    why = (f"'{lo[0]}' found an answer but a wrong one more often, for example "
                           "by picking up a number from the working instead of the final "
                           "answer.")
                findings.append(Finding(
                    HIGH, f"{task}: answer extraction decides the score",
                    f"{metric} is {hi[1]:.3f} with filter '{hi[0]}' but {lo[1]:.3f} with "
                    f"'{lo[0]}'. {why} Report which filter your number uses."))

    for task, rows in run.samples.items():
        for filt, (gen, fails, empty) in parse_failure_rates(rows).items():
            if gen and fails / gen >= 0.05:
                findings.append(Finding(
                    HIGH if fails / gen >= 0.20 else MEDIUM,
                    f"{task} [{filt}]: {_pct(fails, gen)} answers could not be parsed",
                    "These count as wrong. Look at a few responses: the answer format, stop "
                    "strings or max_gen_toks may not fit this model."))
            if gen and empty / gen >= 0.02:
                findings.append(Finding(
                    MEDIUM, f"{task} [{filt}]: {_pct(empty, gen)} responses were empty",
                    "The model stopped at once, often because a stop string or EOS token "
                    "appears right at the start of its answer."))

    for task, cfg in (res.get("configs") or {}).items():
        gk = (cfg or {}).get("generation_kwargs") or {}
        cli = run.config.get("gen_kwargs")
        if isinstance(cli, str):
            cli = {k: v for k, _, v in (p.partition("=") for p in cli.split(",")) if k}
        merged = {**gk, **(cli or {})} if isinstance(cli, dict) else gk
        temp = merged.get("temperature")
        try:
            temp_f = float(temp) if temp is not None else 0.0
        except (TypeError, ValueError):
            temp_f = 0.0
        if str(merged.get("do_sample")).lower() == "true" or temp_f > 0:
            findings.append(Finding(
                MEDIUM, f"{task}: sampling was on",
                "Generation used sampling (do_sample or temperature > 0), so reruns will give "
                "different scores. Use greedy decoding or average several seeds."))

    if not run.samples:
        findings.append(Finding("info", "no per-item samples",
                                "Rerun with --log_samples for parse-failure and prompt checks."))
    findings.sort(key=lambda f: SEVERITY_ORDER[f.severity])
    return AuditReport(run, scores, findings)
