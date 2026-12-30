"""Render reports as plain text, Markdown or JSON."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Any

from .analysis import AuditReport, DiffReport, Finding, ScoreRow

_MARK = {"high": "[HIGH]", "medium": "[MED] ", "low": "[LOW] ", "info": "[INFO]"}


def _num(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def _delta(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:+.1f} pts"


def _short(v: Any, width: int = 48) -> str:
    s = json.dumps(v, default=str) if not isinstance(v, str) else v
    s = s.replace("\n", "\\n")
    return s if len(s) <= width else s[: width - 3] + "..."


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    rows = [list(map(str, r)) for r in rows]
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    out = [line, "  ".join("-" * w for w in widths)]
    out += ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    return out


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    esc = lambda s: str(s).replace("|", "\\|")
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return out


def _score_rows(scores: list[ScoreRow], two: bool):
    for s in scores:
        if two:
            yield [s.task, s.metric, s.filter, _num(s.a), _num(s.b), _delta(s.delta)]
        else:
            yield [s.task, s.metric, s.filter, _num(s.a)]


def _findings_text(findings: list[Finding], verbose: bool) -> list[str]:
    out = []
    for f in findings:
        out.append(f"{_MARK[f.severity]} {f.title}")
        if f.detail:
            out.append(f"       {f.detail}")
        if f.example and (verbose or f.severity == "high"):
            out += [f"         {line}" for line in f.example[: (60 if verbose else 14)]]
    return out


def _findings_md(findings: list[Finding]) -> list[str]:
    out = []
    for f in findings:
        out.append(f"- **{f.severity.upper()}** {f.title}" + (f". {f.detail}" if f.detail else ""))
        if f.example:
            out += ["", "  ```diff" if f.example[0].startswith("---") else "  ```"]
            out += [f"  {line}" for line in f.example[:30]]
            out += ["  ```", ""]
    return out


def _no_findings(report: DiffReport) -> str:
    if not report.differences:
        return "No differences found."
    if report.items:
        return ("Scores and per-item results match. The settings below differ but did not "
                "change any result on these items.")
    return "No differences that usually move scores."


def render_diff(report: DiffReport, fmt: str = "text", verbose: bool = False) -> str:
    if fmt == "json":
        return json.dumps(report.as_dict(), indent=2, default=str)
    md = fmt == "markdown"
    headers = ["task", "metric", "filter", "A", "B", "B - A"]
    out: list[str] = []
    if md:
        out += ["## evalgap: why do these runs disagree?", "",
                f"- **A**: `{report.a.path}`", f"- **B**: `{report.b.path}`", "",
                "### Scores", ""]
        out += _md_table(headers, _score_rows(report.scores, True))
        out += ["", "### Findings", ""]
        out += _findings_md(report.findings) or [_no_findings(report)]
    else:
        out += [f"A: {report.a.path}", f"B: {report.b.path}", ""]
        out += _table(headers, _score_rows(report.scores, True))
        out += ["", "Findings"]
        out += _findings_text(report.findings, verbose) or ["  " + _no_findings(report)]

    diffs = report.differences if verbose else [d for d in report.differences
                                                if d.impact != "low"]
    if diffs:
        title = "Settings that differ" + ("" if verbose else " (low-impact ones hidden; -v shows all)")
        rows = [[d.impact, d.scope, d.key, _short(d.a), _short(d.b)] for d in diffs]
        hdr = ["impact", "scope", "setting", "A", "B"]
        out += ["", f"### {title}", ""] + _md_table(hdr, rows) if md else ["", title] + _table(
            hdr, rows)
    if report.tasks_only_a or report.tasks_only_b:
        out += ["", (f"Tasks only in A: {', '.join(report.tasks_only_a) or '-'}; "
                    f"only in B: {', '.join(report.tasks_only_b) or '-'}")]
    return "\n".join(out) + "\n"


def render_audit(report: AuditReport, fmt: str = "text", verbose: bool = False) -> str:
    if fmt == "json":
        return json.dumps(report.as_dict(), indent=2, default=str)
    headers = ["task", "metric", "filter", "score"]
    if fmt == "markdown":
        out = ["## evalgap audit", "", f"`{report.run.path}`", "", "### Scores", ""]
        out += _md_table(headers, _score_rows(report.scores, False))
        out += ["", "### Findings", ""] + (_findings_md(report.findings) or ["Nothing found."])
    else:
        out = [f"Run: {report.run.path}", ""] + _table(headers, _score_rows(report.scores, False))
        out += ["", "Findings"] + (_findings_text(report.findings, verbose) or ["  Nothing found."])
    return "\n".join(out) + "\n"
