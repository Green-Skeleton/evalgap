"""Hand-built runs for cases the real fixtures don't cover: multiple choice,
--limit, older file layouts, string model_args, sampling, chat models."""

import json
from pathlib import Path

import pytest

from evalgap import LoadError, audit_run, diff_runs, load_run
from evalgap.protocol import run_settings
from evalgap.samples import mcnemar_exact

TS = "2026-01-02T03-04-05.000001"


def mc_row(doc_id, correct, context="Q: pick one\nA:"):
    return {
        "doc_id": doc_id, "doc": {"q": doc_id}, "target": "0",
        "arguments": {"gen_args_0": {"arg_0": context, "arg_1": " yes"},
                      "gen_args_1": {"arg_0": context, "arg_1": " no"}},
        "resps": [[["-0.5", "False"]], [["-1.5", "False"]]],
        "filtered_resps": [["-0.5", "False"], ["-1.5", "False"]],
        "filter": "none", "metrics": ["acc", "acc_norm"],
        "doc_hash": f"h{doc_id}", "prompt_hash": f"p{hash(context) % 997}",
        "target_hash": "t", "acc": float(correct), "acc_norm": float(correct),
    }


def write_run(root: Path, *, model="org/base-7b", n_shot=0, rows=None, limit=None,
              original=None, model_args=None, gen_kwargs=None, chat_template=None,
              legacy=False, extra=None):
    rows = rows if rows is not None else [mc_row(i, i % 2 == 0) for i in range(10)]
    acc = sum(r["acc"] for r in rows) / len(rows)
    folder = root / model.replace("/", "__")
    folder.mkdir(parents=True)
    results = {
        "results": {"toy": {"alias": "toy", "acc,none": acc, "acc_stderr,none": 0.1}},
        "configs": {"toy": {"task": "toy", "output_type": "multiple_choice",
                            "num_fewshot": n_shot, "doc_to_text": "Q: {{q}}\nA:",
                            "generation_kwargs": gen_kwargs or {}}},
        "versions": {"toy": 1.0},
        "n-shot": {"toy": n_shot},
        "n-samples": {"toy": {"original": original or len(rows), "effective": len(rows)}},
        "config": {"model": "hf", "model_args": model_args or f"pretrained={model}",
                   "batch_size": "1", "limit": limit, "gen_kwargs": None},
        "model_name": model,
        "chat_template": chat_template,
        "lm_eval_version": "0.4.13",
    }
    results.update(extra or {})
    if legacy:
        (folder / "results.json").write_text(json.dumps(results))
        (folder / "samples_toy.json").write_text(json.dumps(rows))
    else:
        (folder / f"results_{TS}.json").write_text(json.dumps(results))
        (folder / f"samples_toy_{TS}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return root


def test_multiple_choice_flips_and_significance(tmp_path):
    a = write_run(tmp_path / "a", rows=[mc_row(i, True) for i in range(20)])
    b = write_run(tmp_path / "b", rows=[mc_row(i, i >= 15) for i in range(20)])
    rep = diff_runs(load_run(a), load_run(b))
    c = rep.items[0]
    assert c.metric == "acc" and c.binary
    assert (c.a_only_right, c.b_only_right) == (15, 0)
    assert c.parse_fail_a == c.parse_fail_b == 0  # no parsing in multiple choice
    assert c.p_value == pytest.approx(mcnemar_exact(15, 0))
    assert any("larger than chance" in f.title for f in rep.findings)
    assert any("same prompts, different answers" in f.title for f in rep.findings)


def test_limit_and_different_item_sets(tmp_path):
    a = write_run(tmp_path / "a", rows=[mc_row(i, True) for i in range(10)])
    b = write_run(tmp_path / "b", rows=[mc_row(i, True) for i in range(5)], limit=5,
                  original=10)
    rep = diff_runs(load_run(a), load_run(b))
    assert rep.items[0].shared == 5 and rep.items[0].only_a == 5
    assert any("different items" in f.title for f in rep.findings)
    keys = {d.key: d.impact for d in rep.differences}
    assert keys["config.limit"] == "high"
    assert keys["n-samples.effective"] == "high"
    assert any("only 5 of 10" in f.title for f in audit_run(load_run(b)).findings)


def test_string_model_args_are_compared_per_key(tmp_path):
    a = write_run(tmp_path / "a", model_args="pretrained=org/base-7b,dtype=float16")
    b = write_run(tmp_path / "b", model_args="pretrained=org/base-7b,dtype=bfloat16")
    rep = diff_runs(load_run(a), load_run(b))
    diff = [d for d in rep.differences if d.key.startswith("config.model_args")]
    assert len(diff) == 1 and diff[0].key == "config.model_args.dtype"
    assert diff[0].impact == "medium"


def test_legacy_layout_loads(tmp_path):
    r = load_run(write_run(tmp_path / "a", legacy=True))
    assert r.tasks == ["toy"] and len(r.samples["toy"]) == 10


def test_no_samples_falls_back_to_settings(tmp_path):
    a = write_run(tmp_path / "a", n_shot=0)
    b = write_run(tmp_path / "b", n_shot=5)
    for f in (tmp_path / "a").rglob("samples_*"):
        f.unlink()
    ra, rb = load_run(a), load_run(b)
    assert ra.notes
    rep = diff_runs(ra, rb)
    assert rep.items == []
    assert any(f.severity == "high" and "high-impact" in f.title for f in rep.findings)


def test_picks_newest_results_file_and_pick(tmp_path):
    root = write_run(tmp_path / "a")
    folder = next(root.iterdir())
    newer = folder / "results_2027-01-01T00-00-00.000001.json"
    data = json.loads(next(folder.glob(f"results_{TS}.json")).read_text())
    data["n-shot"]["toy"] = 3
    newer.write_text(json.dumps(data))
    assert load_run(root).results["n-shot"]["toy"] == 3
    assert load_run(root, pick=TS).results["n-shot"]["toy"] == 0


def test_two_models_in_one_folder_is_an_error(tmp_path):
    write_run(tmp_path / "out", model="org/one")
    write_run(tmp_path / "out", model="org/two")
    with pytest.raises(LoadError, match="more than one model"):
        load_run(tmp_path / "out")


def test_not_a_results_file(tmp_path):
    bad = tmp_path / "results_x.json"
    bad.write_text("[1, 2]")
    with pytest.raises(LoadError):
        load_run(bad)


def test_audit_chat_model_without_template_and_sampling(tmp_path):
    r = load_run(write_run(tmp_path / "a", model="org/thing-7b-Instruct",
                           gen_kwargs={"do_sample": True, "temperature": 0.7}))
    t = [f.title for f in audit_run(r).findings]
    assert any("without its chat template" in x for x in t)
    assert any("sampling was on" in x for x in t)


def test_audit_base_model_with_template(tmp_path):
    r = load_run(write_run(tmp_path / "a", model="org/base-7b", chat_template="{{x}}"))
    assert any("base model" in f.title for f in audit_run(r).findings)


def test_volatile_keys_ignored(tmp_path):
    a = write_run(tmp_path / "a", extra={"date": 1, "total_evaluation_time_seconds": "5"})
    b = write_run(tmp_path / "b", extra={"date": 2, "total_evaluation_time_seconds": "9"})
    assert diff_runs(load_run(a), load_run(b)).differences == []
    assert "date" not in run_settings(load_run(a))


@pytest.mark.parametrize("b,c,expected", [(0, 0, 1.0), (5, 5, 1.0), (0, 6, 0.03125)])
def test_mcnemar_exact(b, c, expected):
    assert mcnemar_exact(b, c) == pytest.approx(expected)
