# Changelog

## 0.1.0 (unreleased)

- `evalgap diff A B`: compare two lm-evaluation-harness 0.4.x runs. Ranks differing settings by
  impact, diffs prompts, measures parse failures and how many lost points they explain, counts
  flipped items and runs an exact McNemar test.
- `evalgap audit RUN`: single-run checks (chat template vs model type, strict vs flexible filter
  gap, parse failures, empty responses, `--limit`, sampling).
- Text, Markdown and JSON output; `--fail-on` exit codes for CI.
- Test fixtures written by real lm-eval 0.4.13 with scripted stand-in models.
