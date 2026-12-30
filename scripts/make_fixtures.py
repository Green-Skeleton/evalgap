"""Generate REAL lm-evaluation-harness output files for evalgap's tests and demo.

The runs go through lm_eval's own CLI (`lm_eval run ...`) in-process, so the
results_*.json and samples_*.jsonl files are exactly what
`lm_eval --output_path ... --log_samples` writes. The "models" are scripted
fakes registered with @register_model: no torch, no real LLM.

The Hugging Face Hub (openai/gsm8k) is not reachable from the machine these
were built on, so the task is `gsm8k_local`: a copy of lm_eval's gsm8k.yaml
(same prompt, metric, generation kwargs, strict-match and flexible-extract
filters) over 40 generated arithmetic word problems in GSM8K's "#### <n>"
answer format (tests/fixtures/real/task/).

Usage (from the repo root, with lm_eval==0.4.13 installed):
    python scripts/make_fixtures.py            # regenerate every run
    python scripts/make_fixtures.py run_a      # one run
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "tests" / "fixtures" / "real"
TASK_DIR = REAL / "task"
DATA_DIR = TASK_DIR / "data"
LIMIT = 40

WRONG_RATE = 0.30  # shared by every "model": same underlying correctness
ZERO_SHOT_EXTRA_WRONG = 0.10  # of all items, only when the prompt has no shots
SYSTEM = "You are a careful math tutor."
MODEL_ARGS = "pretrained=scripted/fake-math-v1,answer_style={style}"

RUNS = {
    "run_a": {"style": "hash", "fewshot": 5, "chat": False},
    "run_b_format": {"style": "answer_is", "fewshot": 5, "chat": False},
    "run_c_fewshot": {"style": "hash", "fewshot": 0, "chat": False},
    "run_d_chat": {"style": "hash", "fewshot": 5, "chat": True},
}

# ---------------------------------------------------------------- dataset ----

NAMES = ["Sam", "Alex", "Jordan", "Riley", "Casey", "Morgan", "Taylor", "Jamie"]
ITEMS = ["marbles", "stickers", "apples", "books", "pencils", "coins", "cards"]


def _problem(rng: random.Random) -> dict:
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    kind = rng.choice(["add", "sub", "mul", "div", "two_step"])
    if kind == "add":
        a, b = rng.randint(5, 90), rng.randint(5, 90)
        q = f"{name} has {a} {item} and gets {b} more. How many {item} does {name} have now?"
        c = a + b
        sol = f"{name} ends with {a}+{b}=<<{a}+{b}={c}>>{c} {item}."
    elif kind == "sub":
        a = rng.randint(40, 150)
        b = rng.randint(5, a - 5)
        q = f"{name} had {a} {item} and gave away {b}. How many {item} are left?"
        c = a - b
        sol = f"{name} has {a}-{b}=<<{a}-{b}={c}>>{c} {item} left."
    elif kind == "mul":
        a, b = rng.randint(3, 12), rng.randint(4, 25)
        q = f"{name} buys {a} boxes with {b} {item} in each box. How many {item} is that in total?"
        c = a * b
        sol = f"That is {a}*{b}=<<{a}*{b}={c}>>{c} {item}."
    elif kind == "div":
        b, c = rng.randint(2, 9), rng.randint(3, 20)
        a = b * c
        q = f"{name} shares {a} {item} equally among {b} friends. How many {item} does each friend get?"
        sol = f"Each friend gets {a}/{b}=<<{a}/{b}={c}>>{c} {item}."
    else:
        a, b, p = rng.randint(3, 9), rng.randint(2, 6), rng.randint(2, 15)
        q = (f"{name} buys {a} packs of {item} and each pack costs ${p}. "
             f"{name} also pays ${b} for a bag. How much does {name} spend in dollars?")
        m = a * p
        c = m + b
        sol = (f"The packs cost {a}*{p}=<<{a}*{p}={m}>>{m} dollars. "
               f"In total {m}+{b}=<<{m}+{b}={c}>>{c} dollars.")
    return {"question": q, "answer": f"{sol}\n#### {c}"}


def write_dataset() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261230)
    seen, rows = set(), []
    while len(rows) < LIMIT + 10:
        p = _problem(rng)
        if p["question"] not in seen:
            seen.add(p["question"])
            rows.append(p)
    for split, part in (("train", rows[:10]), ("test", rows[10:])):
        with open(DATA_DIR / f"{split}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in part)


# ------------------------------------------------------------ fake models ----

QUESTION_RE = re.compile(r"Question: (.*?)\nAnswer:", re.DOTALL)


def _frac(text: str, salt: str) -> float:
    """Stable pseudo-random number in [0, 1) from text."""
    h = hashlib.sha256(f"{salt}|{text}".encode()).hexdigest()
    return int(h[:12], 16) / float(16**12)


def register_fake_models() -> None:
    from lm_eval.api.model import LM
    from lm_eval.api.registry import register_model

    gold, test_qs = {}, []
    for split in ("train", "test"):
        for line in (DATA_DIR / f"{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            body, num = r["answer"].rsplit("#### ", 1)
            gold[r["question"].strip()] = (body.strip(), int(num))
            if split == "test":
                test_qs.append(r["question"].strip())
    # Exactly 30% of test items wrong, picked by a stable hash of the question
    # text; zero-shot prompts get exactly 10% (of all items) more wrong.
    by_hash = sorted(test_qs, key=lambda q: _frac(q, "base"))
    n_wrong = round(WRONG_RATE * len(test_qs))
    wrong_always = set(by_hash[:n_wrong])
    rest = sorted(by_hash[n_wrong:], key=lambda q: _frac(q, "zeroshot"))
    wrong_zero_shot = set(rest[:round(ZERO_SHOT_EXTRA_WRONG * len(test_qs))])

    @register_model("scripted_math")
    class ScriptedMathLM(LM):
        """Deterministic fake: answers from a lookup table, wrong on a fixed
        hash-selected subset. answer_style 'hash' ends with '#### n',
        'answer_is' ends with 'The answer is n.'"""

        def __init__(self, pretrained: str = "scripted/fake-math-v1",
                     answer_style: str = "hash", **kwargs) -> None:
            super().__init__()
            self.pretrained = pretrained
            self.answer_style = answer_style

        @property
        def tokenizer_name(self) -> str:
            return "scripted-chat-template-v1"

        def chat_template(self, chat_template: bool | str = False) -> str | None:
            return ("{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n"
                    "{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}")

        def apply_chat_template(self, chat_history, add_generation_prompt: bool = True) -> str:
            out = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in chat_history)
            return out + ("<|assistant|>\n" if add_generation_prompt else "")

        def _answer(self, prompt: str) -> str:
            qs = QUESTION_RE.findall(prompt)
            question = qs[-1].strip()
            body, n = gold[question]
            wrong = question in wrong_always
            if len(qs) == 1 and question in wrong_zero_shot:  # zero-shot only
                wrong = True
            if wrong:
                n = n + 1 + int(_frac(question, "delta") * 7)
                body = "I worked through the numbers step by step."
            if self.answer_style == "hash":
                return f" {body}\n#### {n}"
            return f" {body}\nThe answer is {n}."

        def generate_until(self, requests, disable_tqdm: bool = False):
            return [self._answer(r.arguments[0]) for r in requests]

        def loglikelihood(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError("generate_until only")

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError("generate_until only")


# ------------------------------------------------------------------ runs ----

def cli_args(name: str) -> list[str]:
    cfg = RUNS[name]
    args = ["run", "--model", "scripted_math",
            "--model_args", MODEL_ARGS.format(style=cfg["style"]),
            "--tasks", "gsm8k_local", "--include_path", str(TASK_DIR.relative_to(ROOT)),
            "--num_fewshot", str(cfg["fewshot"]), "--limit", str(LIMIT),
            "--batch_size", "1", "--seed", "0,1234,1234,1234",
            "--output_path", str((REAL / name).relative_to(ROOT)), "--log_samples"]
    if cfg["chat"]:
        args += ["--apply_chat_template", "--fewshot_as_multiturn",
                 "--system_instruction", SYSTEM]
    return args


def _child(name: str) -> None:
    """Runs inside a fresh interpreter: register fakes, then lm_eval's own CLI."""
    register_fake_models()
    from lm_eval.__main__ import cli_evaluate

    sys.argv = ["lm_eval", *cli_args(name)]
    cli_evaluate()


def headline(name: str) -> str:
    res = max((REAL / name).rglob("results_*.json"))
    r = json.loads(res.read_text())["results"]["gsm8k_local"]
    return (f"{name:14s} strict-match={r['exact_match,strict-match']:.3f}  "
            f"flexible-extract={r['exact_match,flexible-extract']:.3f}")


def main(names: list[str]) -> None:
    write_dataset()
    for name in names:
        shutil.rmtree(REAL / name, ignore_errors=True)
        subprocess.run([sys.executable, __file__, "--child", name], cwd=ROOT, check=True)
    for name in names:
        print(headline(name))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        _child(sys.argv[2])
    else:
        main(sys.argv[1:] or list(RUNS))
