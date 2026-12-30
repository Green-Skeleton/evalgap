"""Item-level comparison of two runs, from lm-eval's ``--log_samples`` output."""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field
from typing import Any

INVALID_MARKERS = {"[invalid]", "invalid", "[no_match]"}


def _first(value: Any) -> Any:
    while isinstance(value, list) and value:
        value = value[0]
    return value


def prompt_text(row: dict[str, Any]) -> str:
    """The prompt (or the context, for multiple choice) the model saw."""
    args = row.get("arguments")
    if isinstance(args, dict) and args:
        first = args.get("gen_args_0") or next(iter(args.values()))
        if isinstance(first, dict):
            return str(first.get("arg_0", ""))
    if isinstance(args, list) and args:  # lm-eval < 0.4.3
        return str(_first(args))
    return ""


def response_text(row: dict[str, Any]) -> str:
    value = _first(row.get("resps"))
    return value if isinstance(value, str) else ""


def is_generation(row: dict[str, Any]) -> bool:
    return bool(row.get("resps")) and isinstance(_first(row.get("resps")), str)


def parse_failed(row: dict[str, Any]) -> bool:
    """True when answer extraction found nothing in a generated response."""
    if not is_generation(row):
        return False
    value = _first(row.get("filtered_resps"))
    if not isinstance(value, str):
        return False
    return value.strip().lower() in INVALID_MARKERS


def item_key(row: dict[str, Any]) -> str:
    return str(row.get("doc_hash") or f"doc_id:{row.get('doc_id')}")


def primary_metric(rows: list[dict[str, Any]], wanted: str | None = None) -> str | None:
    for row in rows:
        names = row.get("metrics") or [k for k, v in row.items() if isinstance(v, (int, float))
                                       and k not in ("doc_id",)]
        if wanted:
            if wanted in names or wanted in row:
                return wanted
            continue
        for name in names:
            if isinstance(row.get(name), (int, float)) and not isinstance(row.get(name), bool):
                return name
    return wanted


def split_by_filter(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """filter name -> item key -> row."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row.get("filter", "none")), {})[item_key(row)] = row
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _binary(values: list[float]) -> bool:
    return all(v in (0, 1, 0.0, 1.0, True, False) for v in values)


@dataclass
class FilterComparison:
    task: str
    filter: str
    metric: str | None
    shared: int
    only_a: int
    only_b: int
    score_a: float | None  # mean on shared items
    score_b: float | None
    binary: bool
    a_only_right: int = 0  # A right, B wrong
    b_only_right: int = 0
    p_value: float | None = None
    parse_fail_a: int = 0
    parse_fail_b: int = 0
    empty_a: int = 0
    empty_b: int = 0
    prompts_differ: int = 0
    # Of the items that flipped against the lower run, how many it failed to parse.
    losses_from_parse: int = 0
    losses_with_prompt_change: int = 0
    example_prompt_diff: list[str] = field(default_factory=list)
    example_parse_failure: dict[str, str] | None = None

    @property
    def delta(self) -> float | None:
        if self.score_a is None or self.score_b is None:
            return None
        return self.score_b - self.score_a

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["delta"] = self.delta
        return d


def _prompt_diff(pa: str, pb: str, limit: int = 30) -> list[str]:
    lines = list(difflib.unified_diff(pa.splitlines(), pb.splitlines(), "run A prompt",
                                      "run B prompt", lineterm="", n=1))
    if len(lines) > limit:
        lines = lines[:limit] + [f"... ({len(lines) - limit} more diff lines)"]
    return lines


def compare_filter(task: str, filt: str, rows_a: dict[str, dict[str, Any]],
                   rows_b: dict[str, dict[str, Any]], metric: str | None) -> FilterComparison:
    keys = sorted(set(rows_a) & set(rows_b), key=lambda k: (str(rows_a[k].get("doc_id")), k))
    metric = primary_metric(list(rows_a.values()) + list(rows_b.values()), metric)
    vals_a = [rows_a[k].get(metric) for k in keys] if metric else []
    vals_b = [rows_b[k].get(metric) for k in keys] if metric else []
    numeric = all(isinstance(v, (int, float)) for v in vals_a + vals_b) and bool(keys)
    comp = FilterComparison(
        task=task, filter=filt, metric=metric, shared=len(keys),
        only_a=len(set(rows_a) - set(rows_b)), only_b=len(set(rows_b) - set(rows_a)),
        score_a=sum(vals_a) / len(vals_a) if numeric else None,
        score_b=sum(vals_b) / len(vals_b) if numeric else None,
        binary=numeric and _binary(vals_a + vals_b),
    )
    lower_is_b = comp.delta is not None and comp.delta < 0
    for k in keys:
        ra, rb = rows_a[k], rows_b[k]
        fa, fb = parse_failed(ra), parse_failed(rb)
        comp.parse_fail_a += fa
        comp.parse_fail_b += fb
        comp.empty_a += is_generation(ra) and not response_text(ra).strip()
        comp.empty_b += is_generation(rb) and not response_text(rb).strip()
        pa, pb = prompt_text(ra), prompt_text(rb)
        prompt_changed = (ra.get("prompt_hash") != rb.get("prompt_hash")) if (
            ra.get("prompt_hash") and rb.get("prompt_hash")) else pa != pb
        if prompt_changed:
            comp.prompts_differ += 1
            if not comp.example_prompt_diff:
                comp.example_prompt_diff = _prompt_diff(pa, pb)
        if comp.example_parse_failure is None and (fa != fb):
            bad = rb if fb else ra
            comp.example_parse_failure = {
                "run": "B" if fb else "A",
                "doc_id": str(bad.get("doc_id")),
                "response": response_text(bad)[-400:],
                "target": str(bad.get("target", ""))[-200:],
            }
        if comp.binary:
            a_ok, b_ok = bool(ra.get(metric)), bool(rb.get(metric))
            if a_ok and not b_ok:
                comp.a_only_right += 1
            elif b_ok and not a_ok:
                comp.b_only_right += 1
            lost = (a_ok and not b_ok) if lower_is_b else (b_ok and not a_ok)
            if lost:
                comp.losses_from_parse += fb if lower_is_b else fa
                comp.losses_with_prompt_change += prompt_changed
    if comp.binary:
        comp.p_value = mcnemar_exact(comp.a_only_right, comp.b_only_right)
    return comp


def compare_samples(samples_a: dict[str, list[dict[str, Any]]],
                    samples_b: dict[str, list[dict[str, Any]]],
                    metric: str | None = None) -> list[FilterComparison]:
    out = []
    for task in sorted(set(samples_a) & set(samples_b)):
        fa, fb = split_by_filter(samples_a[task]), split_by_filter(samples_b[task])
        for filt in sorted(set(fa) & set(fb)):
            out.append(compare_filter(task, filt, fa[filt], fb[filt], metric))
    return out


def parse_failure_rates(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int, int]]:
    """filter -> (generated items, parse failures, empty responses)."""
    out: dict[str, tuple[int, int, int]] = {}
    for filt, by_key in split_by_filter(rows).items():
        gen = [r for r in by_key.values() if is_generation(r)]
        out[filt] = (len(gen), sum(parse_failed(r) for r in gen),
                     sum(not response_text(r).strip() for r in gen))
    return out
