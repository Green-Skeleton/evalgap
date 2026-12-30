"""Command line: ``evalgap diff A B`` and ``evalgap audit RUN``."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .analysis import SEVERITY_ORDER, audit_run, diff_runs
from .loader import LoadError, load_run
from .report import render_audit, render_diff


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evalgap",
        description="Explain why two lm-evaluation-harness runs give different scores.")
    p.add_argument("--version", action="version", version=f"evalgap {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--format", choices=["text", "markdown", "json"], default="text")
        sp.add_argument("-v", "--verbose", action="store_true",
                        help="show low-impact settings and longer examples")
        sp.add_argument("--fail-on", choices=["high", "medium", "low"],
                        help="exit with code 1 if a finding is at least this severe (for CI)")

    d = sub.add_parser("diff", help="compare two runs")
    d.add_argument("run_a", help="results file or lm-eval output folder (the baseline)")
    d.add_argument("run_b", help="results file or lm-eval output folder")
    d.add_argument("--pick-a", help="substring to choose among several results files in A")
    d.add_argument("--pick-b", help="substring to choose among several results files in B")
    d.add_argument("--metric", help="per-item metric to compare (default: the task's first)")
    d.add_argument("--alpha", type=float, default=0.05, help="significance level (default 0.05)")
    common(d)

    a = sub.add_parser("audit", help="check one run for common pitfalls")
    a.add_argument("run", help="results file or lm-eval output folder")
    a.add_argument("--pick", help="substring to choose among several results files")
    common(a)
    return p


def _should_fail(findings, level: str | None) -> bool:
    if not level:
        return False
    return any(SEVERITY_ORDER[f.severity] <= SEVERITY_ORDER[level] for f in findings)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "diff":
            report = diff_runs(load_run(args.run_a, args.pick_a), load_run(args.run_b, args.pick_b),
                               metric=args.metric, alpha=args.alpha)
            sys.stdout.write(render_diff(report, args.format, args.verbose))
        else:
            report = audit_run(load_run(args.run, args.pick))
            sys.stdout.write(render_audit(report, args.format, args.verbose))
    except LoadError as exc:
        sys.stderr.write(f"evalgap: {exc}\n")
        return 2
    return 1 if _should_fail(report.findings, args.fail_on) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
