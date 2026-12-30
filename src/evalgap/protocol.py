"""Compare the settings two runs used, and rank each difference by how much it
tends to move scores.

The rankings come from published reproducibility work on LLM benchmarks: few-shot
count, prompt and chat formatting, answer extraction and generation settings move
scores by many points; numeric precision and library versions usually move them a
little; batch size and device rarely matter. See docs/why.md for sources.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .loader import Run

HIGH = "high"
MEDIUM = "medium"
LOW = "low"
IMPACT_ORDER = {HIGH: 0, MEDIUM: 1, LOW: 2}


@dataclass
class Difference:
    scope: str  # "run" or a task name
    key: str
    a: Any
    b: Any
    impact: str
    why: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "key": self.key,
            "a": self.a,
            "b": self.b,
            "impact": self.impact,
            "why": self.why,
        }


# (key prefix, impact, why). The first matching prefix wins, so order matters.
_TASK_RULES: list[tuple[str, str, str]] = [
    ("n-shot", HIGH, "number of few-shot examples in the prompt"),
    ("num_fewshot", HIGH, "number of few-shot examples in the prompt"),
    ("version", HIGH, "task version changed; lm-eval bumps it when prompts or scoring change"),
    ("n-samples.effective", HIGH, "different number of items scored (--limit or a dataset change)"),
    ("doc_to_text", HIGH, "prompt text template"),
    ("doc_to_target", HIGH, "gold answer template"),
    ("doc_to_choice", HIGH, "answer choices"),
    ("description", HIGH, "text placed before the prompt"),
    ("target_delimiter", HIGH, "separator between question and answer"),
    ("fewshot_delimiter", HIGH, "separator between few-shot examples"),
    ("fewshot_config", HIGH, "how few-shot examples are chosen and formatted"),
    ("filter_list", HIGH, "answer extraction (regex/filters) used before scoring"),
    ("metric_list", HIGH, "scoring rule"),
    ("generation_kwargs", HIGH, "generation settings (stop strings, max tokens, sampling)"),
    ("output_type", HIGH, "scoring mode (log-likelihood vs generation)"),
    ("dataset_path", HIGH, "dataset"),
    ("dataset_name", HIGH, "dataset subset"),
    ("dataset_kwargs", HIGH, "dataset loading options"),
    ("test_split", HIGH, "evaluation split"),
    ("validation_split", MEDIUM, "validation split"),
    ("training_split", MEDIUM, "split few-shot examples come from"),
    ("fewshot_split", MEDIUM, "split few-shot examples come from"),
    ("process_docs", HIGH, "document preprocessing"),
    ("process_results", HIGH, "result post-processing"),
    ("repeats", MEDIUM, "number of samples per item"),
    ("task_hash", LOW, "hash of all items, prompts and targets; differs whenever any of them do"),
    ("n-samples.original", MEDIUM, "dataset size differs"),
    ("metadata", LOW, "task metadata"),
]

_RUN_RULES: list[tuple[str, str, str]] = [
    ("chat_template_applied", HIGH, "one run wrapped prompts in the model's chat template"),
    ("chat_template_sha", HIGH, "different chat template"),
    ("fewshot_as_multiturn", HIGH, "few-shot examples sent as separate chat turns"),
    ("system_instruction_sha", HIGH, "different system prompt"),
    ("system_instruction", HIGH, "different system prompt"),
    ("config.gen_kwargs", HIGH, "generation settings passed on the command line"),
    ("config.limit", HIGH, "--limit: only part of each dataset was scored"),
    ("model_name", HIGH, "different model"),
    ("config.model_revision", HIGH, "different model revision"),
    ("config.model_sha", HIGH, "different model weights"),
    ("config.model_args", MEDIUM, "model loading options (dtype, revision, backend options)"),
    ("config.model_dtype", MEDIUM, "numeric precision"),
    ("config.model", MEDIUM, "model backend (hf, vllm, api, ...)"),
    ("max_length", MEDIUM, "context length; long prompts may be cut"),
    ("tokenizer_bos_token", MEDIUM, "BOS token handling"),
    ("tokenizer_eos_token", MEDIUM, "EOS token (where generation stops)"),
    ("eot_token_id", MEDIUM, "end-of-text token (where generation stops)"),
    ("lm_eval_version", MEDIUM, "lm-eval version; task code can change between releases"),
    ("transformers_version", MEDIUM, "transformers version"),
    ("git_hash", LOW, "lm-eval git commit"),
    ("config.fewshot_seed", MEDIUM, "which few-shot examples were drawn"),
    ("config.random_seed", LOW, "random seed"),
    ("config.numpy_seed", LOW, "random seed"),
    ("config.torch_seed", LOW, "random seed"),
    ("config.batch_size", LOW, "batch size (padding can shift log-likelihoods slightly)"),
    ("config.batch_sizes", LOW, "batch size"),
    ("config.device", LOW, "device"),
    ("config.use_cache", LOW, "response cache"),
    ("config.bootstrap_iters", LOW, "bootstrap iterations for the error bar only"),
]

# Keys that change on every run and say nothing about the protocol.
_IGNORED_RUN_KEYS = {
    "date",
    "start_time",
    "end_time",
    "total_evaluation_time_seconds",
    "pretty_env_info",
    "model_name_sanitized",
    "upper_git_hash",
    "chat_template",  # compared through chat_template_sha / chat_template_applied
    "model_source",
}

# Task-config keys whose value is run-specific noise.
_IGNORED_TASK_KEYS = {"metadata.config_source", "metadata.pretrained"}


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict) and value:
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        out[prefix] = value


def _rule(key: str, rules: Iterable[tuple[str, str, str]]) -> tuple[str, str] | None:
    for prefix, impact, why in rules:
        if key == prefix or key.startswith((prefix + ".", prefix + "[")):
            return impact, why
    return None


def _parse_arg_string(value: Any) -> Any:
    """lm-eval stores model_args either as a dict or as 'a=1,b=2'."""
    if not isinstance(value, str) or "=" not in value:
        return value
    parsed: dict[str, str] = {}
    for part in value.split(","):
        k, sep, v = part.partition("=")
        if not sep:
            return value
        parsed[k.strip()] = v.strip()
    return parsed


def run_settings(run: Run) -> dict[str, Any]:
    """Flatten the run-wide settings into dotted keys."""
    res = run.results
    out: dict[str, Any] = {}
    for key, value in res.items():
        if key in ("results", "groups", "group_subtasks", "configs", "versions", "n-shot",
                   "higher_is_better", "n-samples", "samples", "task_hashes"):
            continue
        if key in _IGNORED_RUN_KEYS:
            continue
        if key == "config" and isinstance(value, dict):
            cfg = dict(value)
            if "model_args" in cfg:
                cfg["model_args"] = _parse_arg_string(cfg["model_args"])
            if "gen_kwargs" in cfg:
                cfg["gen_kwargs"] = _parse_arg_string(cfg["gen_kwargs"]) or None
            _flatten("config", cfg, out)
            continue
        out[key] = value
    out["chat_template_applied"] = bool(res.get("chat_template"))
    if "system_instruction_sha" in res:
        out.pop("system_instruction", None)  # compared through the sha
    return out


def task_settings(run: Run, task: str) -> dict[str, Any]:
    res = run.results
    out: dict[str, Any] = {}
    if task in res.get("n-shot", {}):
        out["n-shot"] = res["n-shot"][task]
    if task in res.get("versions", {}):
        out["version"] = res["versions"][task]
    if task in res.get("n-samples", {}):
        _flatten("n-samples", res["n-samples"][task], out)
    if task in res.get("task_hashes", {}):
        out["task_hash"] = res["task_hashes"][task]
    cfg = res.get("configs", {}).get(task)
    if isinstance(cfg, dict):
        flat: dict[str, Any] = {}
        for k, v in cfg.items():
            if k in ("task", "tag", "group", "task_alias"):
                continue
            if k == "num_fewshot" and "n-shot" in out:
                continue  # same fact as n-shot
            if k == "metadata" and isinstance(v, dict):
                v = {mk: mv for mk, mv in v.items() if f"metadata.{mk}" not in _IGNORED_TASK_KEYS}
                if "version" in v and "version" in out:
                    v.pop("version")
            if isinstance(v, (list, dict)):
                # Keep structured values whole: a filter list is one setting.
                flat[k] = v
            else:
                flat[k] = v
        out.update(flat)
    return out


def _norm(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _diff_maps(a: dict[str, Any], b: dict[str, Any], scope: str,
               rules: list[tuple[str, str, str]]) -> list[Difference]:
    diffs = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, "<missing>"), b.get(key, "<missing>")
        if _norm(va) == _norm(vb):
            continue
        rule = _rule(key, rules)
        impact, why = rule if rule else (LOW, "other setting")
        diffs.append(Difference(scope, key, va, vb, impact, why))
    return diffs


def compare_protocols(a: Run, b: Run, tasks: list[str] | None = None) -> list[Difference]:
    """Every setting that differs between the runs, most score-moving first."""
    diffs = _diff_maps(run_settings(a), run_settings(b), "run", _RUN_RULES)
    for task in tasks if tasks is not None else shared_tasks(a, b):
        diffs.extend(_diff_maps(task_settings(a, task), task_settings(b, task), task, _TASK_RULES))
    diffs.sort(key=lambda d: (IMPACT_ORDER[d.impact], d.scope != "run", d.scope, d.key))
    return diffs


def shared_tasks(a: Run, b: Run) -> list[str]:
    return sorted(set(a.tasks) & set(b.tasks))
