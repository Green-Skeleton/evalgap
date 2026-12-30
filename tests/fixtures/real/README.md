# Real lm_eval output fixtures

Every `results_*.json` and `samples_*.jsonl` here was written by
**lm-evaluation-harness 0.4.13** (`pip install lm_eval==0.4.13`) through its own
CLI, the same as `lm_eval run ... --output_path <dir> --log_samples`. The files
have not been edited.

The "models" are **scripted fakes** (`scripted_math`, registered with
`@register_model` in `scripts/make_fixtures.py`). They are not real LLMs and use
no torch. Each one looks up the gold answer for the last `Question:` in the
prompt and gets a fixed 30% of items wrong (12 of 40, chosen by a hash of the
question). Every run shares that same underlying correctness.

**Task.** The Hugging Face Hub (`openai/gsm8k`) could not be reached when these
were built, so the task is `gsm8k_local` (`task/`). It is a copy of lm_eval's
`gsm8k.yaml`: the same prompt, `exact_match` metric, gen kwargs, and
`strict-match` and `flexible-extract` filters. It runs over 40 test problems
and 10 few-shot problems, all generated arithmetic word problems in GSM8K's
`#### <n>` answer format. Every run uses `--limit 40`.

| run | what differs | strict-match | flexible-extract |
|---|---|---|---|
| `run_a` | baseline: 5-shot, answers end `#### n` | 0.700 | 0.700 |
| `run_b_format` | answers end `The answer is n.` | 0.000 | 0.700 |
| `run_c_fewshot` | `--num_fewshot 0`; the fake gets 4 more items wrong when zero-shot | 0.600 | 0.600 |
| `run_d_chat` | `--apply_chat_template --fewshot_as_multiturn --system_instruction "You are a careful math tutor."` | 0.700 | 0.700 |

To regenerate, run this from the repo root. It rewrites `task/data` and every
run directory, and the timestamps in the file names will change.

```
python -m venv venv-lmeval && venv-lmeval/bin/pip install "lm_eval==0.4.13"
venv-lmeval/bin/python scripts/make_fixtures.py            # or: ... run_a
```
