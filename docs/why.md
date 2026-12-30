# Why evalgap exists

## The problem

People who evaluate language models keep getting scores that don't match: a model card, a
leaderboard, a paper and their own run all disagree, or their own rerun moves by several points.
The usual answers in forums are "settings differ" and "benchmarks are hard to reproduce", which
is true but doesn't say which setting, or whether the gap is real.

## Who has it, with evidence

- **Researchers and model builders comparing to published numbers.** An audit of published
  benchmark results found that only 0.69% of model-benchmark pairs appear in more than one source,
  and 58% of those differ by more than 5 points. In controlled runs, prompt format explained about
  27% of GSM8K score variance; Qwen2.5-14B scored 58.5% with a plain prompt and 2.5% with a
  chain-of-thought prompt, mostly because the output left out the delimiter the parser expects. A
  parser change on MATH Level 5 moved scores by 4.66 points on average across 3,751 models.
  ([LLM Evaluation Discrepancies and How to Prevent Them, arXiv:2612.11906](https://arxiv.org/abs/2612.11906))
- **People running lm-eval themselves.** A Hugging Face forum thread asks why scores for Phi,
  Llama and Qwen can't be reproduced with lm-eval defaults; the answers list evaluation code,
  tokenizer and library versions, prompt formatting and generation options, but no way to check
  which one applies.
  ([HF forum](https://discuss.huggingface.co/t/why-cant-i-reproduce-benchmark-scores-from-papers-like-phi-llama-or-qwen-am-i-doing-something-wrong-or-is-this-normal/157027))
- **Leaderboards.** Hugging Face found LLaMA 65B at 0.637 on MMLU under HELM, 0.636 under the
  original implementation and 0.488 under the lm-eval harness of the time, from differences in
  prompt format and scoring method.
  ([What's going on with the Open LLM Leaderboard?](https://huggingface.co/blog/open-llm-leaderboard-mmlu))
- **The lm-eval maintainers** recommend sharing exact prompts, code and model outputs so others
  can recompute scores and run significance tests.
  ([Lessons from the Trenches on Reproducible Evaluation of Language Models, arXiv:2405.14782](https://arxiv.org/abs/2405.14782))

## Why existing tools fall short

Checked in December 2026:

- **Statistics tools** such as [evalci](https://pypi.org/project/evalci/) and
  [osel](https://github.com/orridian/osel) compare two runs item by item and give confidence
  intervals and paired tests. The evalci paper says it "cannot correct for evaluation-protocol
  inconsistency upstream of those numbers": they tell you *whether* runs differ, not *why*.
- **Regression diff tools** (for example eval-diff) list which items got worse, for promptfoo-style
  outputs, without reading lm-eval settings or prompts.
- **Reporting specs** such as EVALSPEC (from arXiv:2612.11906) say what to record, but don't
  compare two runs you already have.
- **lm-eval itself** records the settings, prompt hashes and filtered answers, but has no command
  to compare two runs.

## Scope

evalgap 0.1 reads lm-eval 0.4.x output and reports, ranked:

1. item-level facts measured from your files: different item sets, prompts that changed (with a
   diff), answers that failed to parse and how many lost points they explain, items that flipped;
2. whether the gap is bigger than chance (exact McNemar test on paired 0/1 items);
3. every setting that differs, ranked high/medium/low by how much it usually moves scores.

`evalgap audit` checks one run for the pitfalls above. It never runs a model and has no
dependencies outside the standard library, so it fits in CI.

Not in scope for 0.1: other harnesses, continuous-metric significance, deciding which run is
"right".
