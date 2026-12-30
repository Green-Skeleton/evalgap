# Contributing to evalgap

Thanks for helping. Issues and pull requests are welcome.

## Set up

```bash
git clone https://github.com/Green-Skeleton/evalgap
cd evalgap
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check src tests scripts
```

## Good first contributions

- **A pair of real results files** where evalgap gave a wrong or unhelpful explanation. Strip
  anything private first. These make the best test cases.
- **Another harness**: a loader that turns lighteval, Inspect or OpenAI evals logs into the same
  `Run` shape (`src/evalgap/loader.py`).
- **Better impact ranks** in `src/evalgap/protocol.py`, with a source.
- **More audit checks** in `src/evalgap/analysis.py`, each with a test.

## Rules

- Keep runtime dependencies at zero. Dev tools (pytest, ruff) are fine.
- Every new finding or setting rule needs a test. Prefer real lm-eval output; the fixture
  generator is `scripts/make_fixtures.py` (needs `pip install lm_eval==0.4.13` in a separate venv).
- A finding must say what to check next, in plain words.

## Use of AI in this project

This project was started with help from an AI coding assistant (Claude). The maintainer chose the
problem, reviews the code and is responsible for what is merged. If you use AI tools in a
contribution, that's fine: say so in the pull request, make sure you understand and have tested
every line you submit, and don't send changes you couldn't explain in review.
