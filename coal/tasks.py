"""Questions, prompts and scoring. All bases are asked zero-shot, each in its own chat format."""
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

DATA = Path(os.environ.get("COAL_DATA", Path(__file__).resolve().parents[1] / "data"))
SPLIT_SEED = 20261224          # fixed shuffle of the training questions


@dataclass
class Item:
    id: int
    kind: str                  # "number", "math" or "code"
    text: str                  # the question
    gold: str                  # the answer; for code, the program that checks it
    solution: str = ""         # a worked solution, if there is one
    stub: str = ""             # code: put in front of an answer that contains only a function body


# ---- questions -----------------------------------------------------------------------------------
def gsm8k(split):
    rows = pq.read_table(DATA / f"gsm8k_{split}.parquet").to_pylist()
    items = [Item(i, "number", r["question"], r["answer"].split("####")[-1].strip(),
                  re.sub(r"<<[^>]*>>", "", r["answer"]).split("####")[0].strip()) for i, r in enumerate(rows)]
    if split == "train":       # fixed shuffle, so that slices taken from it do not overlap
        items = [items[i] for i in torch.randperm(len(rows), generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()]
    return items


def math500(split):
    rows = [json.loads(line) for line in (DATA / "math500.jsonl").read_text(encoding="utf-8").splitlines()]
    return [Item(i, "math", r["problem"], r["answer"], r["solution"]) for i, r in enumerate(rows)]


def math(split):
    """MATH problems that are not in MATH-500, in a fixed shuffle."""
    test = {q.text.strip() for q in math500("test")}
    rows = {r["problem"].strip(): r for r in pq.read_table(DATA / f"math_{split}.parquet").to_pylist()}      # each problem once
    items = [Item(i, "math", r["problem"], r["answer"], r["solution"]) for i, (p, r) in enumerate(rows.items()) if p not in test and r["answer"]]
    return [items[i] for i in torch.randperm(len(items), generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()]


def humaneval(split):
    rows = pq.read_table(DATA / "humaneval.parquet").to_pylist()
    return [Item(i, "code", r["prompt"], f"{r['test']}\n\ncheck({r['entry_point']})\n", r["canonical_solution"], r["prompt"])
            for i, r in enumerate(rows)]


def mbpp(split):
    rows = pq.read_table(DATA / "mbpp_test.parquet").to_pylist()
    return [Item(r["task_id"], "code", r["text"].strip() + "\n\n" + "\n".join(r["test_list"]),
                 (r["test_setup_code"] or "") + "\n" + "\n".join(r["test_list"]) + "\n", r["code"]) for r in rows]


def questions(spec):
    """"gsm8k-train:0:1000" -> 1000 questions; "math500-test" -> all of them"""
    name, *cut = spec.split(":")
    data, split = name.split("-")
    items = {"gsm8k": gsm8k, "math": math, "math500": math500, "humaneval": humaneval, "mbpp": mbpp}[data](split)
    return items[int(cut[0]):int(cut[0]) + int(cut[1])] if cut else items


# ---- answers -------------------------------------------------------------------------------------
def boxed(text):
    """Content of the last \\boxed{...}, or None."""
    k = text.rfind("\\boxed{")
    if k < 0:
        return None
    depth, out = 0, ""
    for ch in text[k + 6:]:
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return out[1:]
        out += ch
    return None


def number(text):
    found = re.findall(r"-?\d[\d,]*\.?\d*", (text or "").replace("\\!", "").replace("{,}", ","))
    return float(found[-1].replace(",", "").rstrip(".")) if found else None


def same_math(a, b):
    """Equal after removing layout, or equal in value according to math-verify."""
    def plain(s):
        s = re.sub(r"\\(left|right|displaystyle|,|;|!|:)|\\?\$|\s|\^\{?\\circ\}?|\\?%", "", s.replace("dfrac", "frac").replace("tfrac", "frac"))
        s = re.sub(r"\\(text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\2", s)
        return s.strip(".")
    if plain(a) == plain(b):
        return True
    from math_verify import parse, verify
    try:
        return bool(verify(parse(f"${b}$"), parse(f"${a}$")))
    except Exception:          # an answer that cannot be parsed is wrong
        return False


def code_of(text, stub):
    """The last fenced block with a function in it; a bare function body is completed with the question's stub."""
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, flags=re.S)
    code = next((b for b in reversed(blocks) if "def " in b), blocks[-1] if blocks else text)
    return code if "def " in code else stub + code


def passes(program, seconds=10, gigabytes=4):
    """Runs a generated program in a separate process and an empty folder, with limits on time, memory and file size.
    This is not a security sandbox."""
    def limit():
        for what, n in ((resource.RLIMIT_CPU, seconds), (resource.RLIMIT_AS, gigabytes << 30), (resource.RLIMIT_FSIZE, 1 << 20)):
            resource.setrlimit(what, (n, n))
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "main.py").write_text(program, encoding="utf-8")
        try:
            return subprocess.run([sys.executable, "-I", "main.py"], cwd=folder, timeout=seconds, preexec_fn=limit, env={"PATH": "/usr/bin"},
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def score(items, texts, need_box=False):
    """1 or 0 per answer, scored on the text after </think>. Without \\boxed{}, a math answer is the last number
    (ALoDLM's scorer), or wrong if `need_box` (Basil's scorer)."""
    texts = [t.rsplit("</think>", 1)[-1] for t in texts]

    def value(item, text):
        inside = boxed(text)
        if inside is None and need_box:
            return 0
        if item.kind == "math":
            guess = inside if inside is not None else str(number(text))
            return int(same_math(guess, item.gold))
        x, y = number(inside if inside is not None else text), number(item.gold)
        return int(x is not None and abs(x - y) < 1e-6)
    if items and items[0].kind == "code":
        with ThreadPoolExecutor(min(16, os.cpu_count())) as pool:
            return [int(x) for x in pool.map(passes, [f"{code_of(t, q.stub)}\n\n{q.gold}" for q, t in zip(items, texts)])]
    return [value(q, t) for q, t in zip(items, texts)]


# ---- chat formats ----------------------------------------------------------------------------------
class QwenChat:
    """ALoDLM: Qwen3 template with thinking switched off."""
    need_box = False
    ASK = {"number": "{}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
           "math": "{}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
           "code": "{}\n\nWrite the whole function in one ```python code block."}

    def __init__(self, folder):
        self.tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.stop = {self.tok.token_to_id("<|im_end|>"), self.tok.token_to_id("<|endoftext|>")}

    def prompt(self, item):
        return self.encode(f"<|im_start|>user\n{self.ASK[item.kind].format(item.text)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids)


class BasilChat:
    """Basil: ChatML with the bare question, left-padded to whole blocks. `think=False` fills in an empty think block.
    Text is encoded without the control tokens, so a question can never contain one."""
    need_box = True

    def __init__(self, folder, think=True, block=32):
        raw = (Path(folder) / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8")
        self.tok, plain = Tokenizer.from_str(raw), json.loads(raw)
        plain["added_tokens"] = []
        self.plain, self.block = Tokenizer.from_str(json.dumps(plain)), block
        self.id = {n: self.tok.token_to_id(n) for n in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|pad|>")}
        self.stop, self.think = {self.id["<|im_end|>"]}, think

    def encode(self, text):
        return self.plain.encode(text, add_special_tokens=False).ids

    def prompt(self, item):
        i, e = self.id, self.encode
        ids = [i["<|im_start|>"], *e("user\n" + item.text), i["<|im_end|>"], *e("\n"), i["<|im_start|>"], *e("assistant\n")]
        if not self.think:
            ids += [i["<think>"], *e("\n\n"), i["</think>"], *e("\n\n")]
        return [i["<|pad|>"]] * (-len(ids) % self.block) + ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


SHOTS = [("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
          "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
         ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
          "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
         ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
          "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
         ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
          "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
         ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
          "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
         ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
          "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
         ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
          "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
         ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
          "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8.")]


class FewShot:
    """LDLM is a base model: the eight worked examples of lm-eval's `gsm8k_cot` task, then the question."""
    need_box = False

    def __init__(self, folder):
        self.tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.head = "".join(f"Q: {q}\nA: {a}\n\n" for q, a in SHOTS)

    def prompt(self, item):
        return self.tok.encode(f"{self.head}Q: {item.text}\nA:").ids

    def stop(self, tokens):
        """Length of a finished answer: up to the end-of-text token or the start of a next question."""
        cut = lambda n: 1 in tokens[:n] or any(s in self.decode(tokens[:n]) for s in ("Q:", "<|im_end|>"))      # 1: end of text
        if not cut(len(tokens)):
            return None
        lo, hi = 0, len(tokens)                       # the shortest prefix that contains a stop, without its last token
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if cut(mid) else (mid, hi)
        return lo

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


# ---- running text, for base models --------------------------------------------------------------------
def documents(spec, tok, length):
    """"wiki-validation:0:64" -> the first `length` tokens of 64 WikiText-103 articles, headings removed and the
    tokenised punctuation undone; with a fourth number, as in "wiki-validation:0:64:512", those after that many tokens.
    Returns (id, tokens) pairs."""
    name, start, n, *skip = spec.split(":")
    a = int(skip[0]) if skip else 0
    docs, cur = [], []
    rows = pq.read_table(DATA / f"wikitext103_{name.split('-')[1]}.parquet").to_pylist()
    for t in [r["text"] for r in rows] + [" = end = \n"]:
        if re.match(r"^ = [^=]+ = \n$", t):
            docs.append("".join(cur))
            cur = []
        elif not re.match(r"^ = = ", t):
            for x, y in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" ,", ","), (" .", "."), (" 's", "'s"), (" ;", ";"),
                         (" :", ":"), ("( ", "("), (" )", ")")):
                t = t.replace(x, y)
            if t.strip():
                cur.append(t.strip() + "\n")
    ids = [tok.encode(d).ids for d in docs if d]
    good = [(i, d[a:a + length]) for i, d in enumerate(ids) if len(d) >= a + length]
    return good[int(start):int(start) + int(n)]


def random_order(items, blocks, block, per_pass, seed=0):
    """For teacher forcing on running text: the pass that writes each token, `per_pass` random positions at a time."""
    out = []
    for i in items:
        g = torch.Generator().manual_seed(seed * 1_000_003 + i)
        out.append([int(x) // per_pass for _ in range(blocks) for x in torch.randperm(block, generator=g).argsort()])
    return out
