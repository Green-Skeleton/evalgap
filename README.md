# evalgap

**Explain why two [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) runs give different scores.**

You ran a benchmark and got 54%. The model card says 71%. Or you reran last month's eval and
lost 6 points. Was it the model, the prompt, the answer parser, or just noise? Today you find out
by diffing JSON files by hand and reading hundreds of responses.

`evalgap` reads the files lm-eval already writes (`results_*.json` and, with `--log_samples`,
`samples_*.jsonl`) and tells you:

- **which settings differ**, ranked by how much they usually move scores (few-shot count, chat
  template, system prompt, answer filters, generation settings, `--limit`, dtype, versions, ...);
- **whether the model saw different prompts**, with a diff of the first prompt that changed;
- **whether answers failed to parse**, how many of the lost points that explains, and an example;
- **which items flipped**, and whether the gap is bigger than chance (exact McNemar test on the
  paired items);
- with `evalgap audit`, **common pitfalls in a single run**: a chat model scored without its chat
  template, a big gap between strict and flexible answer filters, `--limit` subsets, empty
  responses, sampling turned on.

No dependencies beyond the Python standard library. It never runs a model.

## Why this exists

Score gaps between "the same" evaluation are common and large. A December 2026 audit of
published results found that when the same model and benchmark appear in more than one source,
58% of the pairs differ by more than 5 points, and that prompt format alone explained about 27% of
GSM8K score variance in controlled runs ([arXiv:2612.11906](https://arxiv.org/abs/2612.11906)).
Hugging Face found LLaMA 65B scoring 0.637 on MMLU in one implementation and 0.488 in another
([blog](https://huggingface.co/blog/open-llm-leaderboard-mmlu)). The lm-eval authors recommend
sharing model outputs so others can recompute and test scores
([arXiv:2405.14782](https://arxiv.org/abs/2405.14782)), and lm-eval can already log them. What was
missing is a tool that reads those logs and says *why* two runs disagree. Existing comparison tools
give statistics (confidence intervals, paired tests) but don't look at the settings or prompts. See
[docs/why.md](docs/why.md) for the full rationale.

## Install

```bash
pip install evalgap            # once published
# or, from a clone:
pip install -e .
```

Python 3.10 or newer.

## Quickstart

Run lm-eval twice with `--log_samples` (and `--output_path`), then point evalgap at the two output
folders or results files:

```bash
lm_eval --model hf --model_args pretrained=my/model --tasks gsm8k --log_samples --output_path out/a
lm_eval --model hf --model_args pretrained=my/model --tasks gsm8k --log_samples --output_path out/b \
        --apply_chat_template

evalgap diff out/a out/b
evalgap audit out/b
```

Try it on the real lm-eval output in this repo:

```bash
evalgap diff tests/fixtures/real/run_a tests/fixtures/real/run_b_format
```

```text
task         metric       filter            A       B       B - A
-----------  -----------  ----------------  ------  ------  ---------
gsm8k_local  exact_match  flexible-extract  0.7000  0.7000  +0.0 pts
gsm8k_local  exact_match  strict-match      0.7000  0.0000  -70.0 pts

Findings
[HIGH] gsm8k_local [strict-match]: run B's answers could not be parsed
       The answer extractor found nothing in 40/40 (100%) of run B's responses (the other
       run: 0/40 (0%)). These count as wrong even when the reasoning is right, so check the
       answer format, the stop strings and max_gen_toks. That accounts for 28 of the 28 items
       run B got wrong that the other run got right.
         run B, doc 0, end of response:
           I worked through the numbers step by step.
           The answer is 62.
         end of gold answer:
           Casey ends with 22+36=<<22+36=58>>58 cards.
           #### 58
[INFO] gsm8k_local [strict-match]: the -70.0 pts gap is larger than chance
       0 items improved and 28 got worse (exact McNemar p=7.45e-09, 40 paired items).

Settings that differ (low-impact ones hidden; -v shows all)
impact  scope  setting                         A     B
------  -----  ------------------------------  ----  ---------
medium  run    config.model_args.answer_style  hash  answer_is
```

Run B's "model" got exactly the same questions right; it just wrote "The answer is 62." instead
of GSM8K's `#### 62`, so the strict regex found nothing. This is the same failure the 2612.11906
audit saw on a real model (58.5% with one prompt, 2.5% with another, mostly from a missing
delimiter).

Other fixtures show a few-shot change (`run_c_fewshot`) and a chat template plus system prompt
(`run_d_chat`):

```bash
evalgap diff tests/fixtures/real/run_a tests/fixtures/real/run_d_chat
```

The fixtures were written by lm-eval 0.4.13 itself, with scripted stand-in models so they are
small and deterministic; see [tests/fixtures/real/README.md](tests/fixtures/real/README.md).

## Inputs

Each run argument can be any of:

- a `results_<timestamp>.json` file;
- the model folder that holds it (`out/a/my__model/`);
- the `--output_path` folder above that (`out/a/`).

If a folder holds several results files for one model, the newest is used; pass
`--pick-a`/`--pick-b` (or `--pick` for `audit`) with part of a file name to choose another.
Samples files written next to the results file are picked up automatically. Without samples,
evalgap still compares the settings.

## Output and CI

```bash
evalgap diff out/a out/b --format markdown > gap.md    # paste into a PR or issue
evalgap diff out/a out/b --format json                 # for scripts
evalgap audit out/b --fail-on high                     # exit 1 if a high-severity finding
```

Exit codes: `0` ok, `1` a finding at or above `--fail-on`, `2` the input could not be read.

Use `-v` to show low-impact settings (seeds, batch size, device) and longer examples, and
`--metric` to choose which per-item metric to compare when a task has several.

## How the impact ranking works

Each setting has a fixed rank in [`src/evalgap/protocol.py`](src/evalgap/protocol.py):

| Rank | Settings |
|---|---|
| high | few-shot count, task version, prompt templates and delimiters, answer filters, metrics, generation settings, chat template, few-shot as multi-turn, system prompt, `--limit`, dataset and split, model and revision |
| medium | model loading options (dtype, backend args), context length, BOS/EOS tokens, lm-eval and transformers versions, few-shot seed |
| low | other seeds, batch size, device, cache, bootstrap iterations |

The ranks are a starting point drawn from the sources in [docs/why.md](docs/why.md), not a
measurement for your model. Item-level findings (prompts, parsing, flips) are measured from your
files and come first.

## Limits

- Only lm-evaluation-harness 0.4.x output for now. Other harnesses (lighteval, Inspect, OpenAI
  evals) are good first contributions.
- Flip counts and the significance test need a 0/1 per-item metric (accuracy, exact match).
  Continuous metrics (F1, BLEU) get score deltas only.
- "Could not be parsed" means lm-eval's filter returned `[invalid]`. A filter that grabs the
  wrong number instead of nothing is not caught.
- The audit's chat-model check guesses from the model name (`instruct`, `chat`, `-it`, ...).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports with a pair of real results files are the
most useful thing you can send.

## License

MIT
