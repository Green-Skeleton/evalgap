"""evalgap: explain why two lm-evaluation-harness runs give different scores."""

__version__ = "0.1.0"

from .analysis import AuditReport, DiffReport, Finding, audit_run, diff_runs
from .loader import LoadError, Run, load_run

__all__ = [
           "AuditReport",
           "DiffReport",
           "Finding",
           "LoadError",
           "Run",
           "__version__",
           "audit_run",
           "diff_runs",
           "load_run",
]
