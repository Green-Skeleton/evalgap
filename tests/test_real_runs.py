"""Tests against real lm-eval 0.4.13 output (see tests/fixtures/real/README.md)."""

from pathlib import Path

import pytest

from evalgap import audit_run, diff_runs, load_run
from evalgap.cli import main

REAL = Path(__file__).parent / "fixtures" / "real"


def run(name):
    return load_run(REAL / name)


def titles(report):
    return [f.title for f in report.findings]


def test_loads_folder_and_samples():
    r = run("run_a")
    assert r.tasks == ["gsm8k_local"]
    # lm-eval writes one row per document per filter: 40 docs x 2 filters
    assert len(r.samples["gsm8k_local"]) == 80
    assert r.model_name == "scripted/fake-math-v1"


def test_answer_format_change_is_blamed_on_parsing():
    rep = diff_runs(run("run_a"), run("run_b_format"))
    strict = next(c for c in rep.items if c.filter == "strict-match")
    flexible = next(c for c in rep.items if c.filter == "flexible-extract")
    assert strict.parse_fail_b == 40 and strict.parse_fail_a == 0
    assert strict.delta == pytest.approx(-0.7)
    assert strict.losses_from_parse == strict.a_only_right == 28
    assert flexible.delta == 0 and flexible.a_only_right == flexible.b_only_right == 0
    first = rep.findings[0]
    assert first.severity == "high" and "could not be parsed" in first.title
    assert "28 of the 28" in first.detail
    # Parsing explains every flip, so the "same prompts" finding is not raised.
    assert not any("same prompts" in t for t in titles(rep))


def test_fewshot_change_is_found_in_settings_and_prompts():
    rep = diff_runs(run("run_a"), run("run_c_fewshot"))
    keys = {(d.scope, d.key): d for d in rep.differences}
    assert keys[("gsm8k_local", "n-shot")].a == 5
    assert keys[("gsm8k_local", "n-shot")].b == 0
    assert keys[("gsm8k_local", "n-shot")].impact == "high"
    prompt = [f for f in rep.findings if "different prompts" in f.title]
    assert len(prompt) == 1  # reported once per task, not once per filter
    assert "n-shot" in prompt[0].detail
    chance = [f for f in rep.findings if "could be chance" in f.title]
    assert chance and "p=0.125" in chance[0].detail


def test_chat_template_change():
    rep = diff_runs(run("run_a"), run("run_d_chat"))
    high = {d.key for d in rep.differences if d.impact == "high"}
    assert {"chat_template_applied", "chat_template_sha", "fewshot_as_multiturn",
            "system_instruction_sha"} <= high
    prompt = next(f for f in rep.findings if "different prompts" in f.title)
    assert any("<|system|>" in line for line in prompt.example)


def test_identical_runs_have_no_findings():
    rep = diff_runs(run("run_a"), run("run_a"))
    assert rep.findings == []
    assert rep.differences == []


def test_audit_flags_filter_gap_and_parse_failures():
    rep = audit_run(run("run_b_format"))
    t = titles(rep)
    assert any("answer extraction decides the score" in x for x in t)
    assert any("40/40 (100%) answers could not be parsed" in x for x in t)
    assert audit_run(run("run_a")).findings == []


@pytest.mark.parametrize("fmt", ["text", "markdown", "json"])
def test_cli_formats(capsys, fmt):
    code = main(["diff", str(REAL / "run_a"), str(REAL / "run_b_format"), "--format", fmt])
    out = capsys.readouterr().out
    assert code == 0
    assert "strict-match" in out


def test_cli_fail_on(capsys):
    assert main(["diff", str(REAL / "run_a"), str(REAL / "run_b_format"),
                 "--fail-on", "high"]) == 1
    assert main(["audit", str(REAL / "run_a"), "--fail-on", "medium"]) == 0
    capsys.readouterr()


def test_cli_bad_path(capsys):
    assert main(["audit", str(REAL / "does-not-exist")]) == 2
    assert "does not exist" in capsys.readouterr().err
