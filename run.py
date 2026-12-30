"""Runs cache policies on a benchmark, or scores them on fixed answers. All policies see the same questions and random draws.

    python run.py --base basil-1b --data gsm8k-test --policies "matched;single,S=1,start=warm,first=4" --out DIR
    python run.py --base basil-1b --data gsm8k-test --teacher DIR/<file>.texts.gz --policies "..." --out DIR
    python run.py --base ldlm-1.3b-control-anneal-s1337 --data wiki-test:0:60 --max_new 256 --teacher order,k=4 --policies "..." --out DIR

`--policies` takes policy strings (coal/block.py for Basil and LDLM, coal/window.py for ALoDLM) separated by `;`, or names from
`coal/methods.py`. With --teacher the answers are fixed and the loss of every token at the moment it is written is recorded.
One JSON per policy goes to --out; an existing one is not computed again. The first policy is the baseline of the paired
differences printed at the end.
"""
import argparse
import json
import time

import torch

from coal import io, tasks
from coal.bases import Base
from coal.methods import resolve
from coal.names import DECODE, run_file


def arguments(argv=None):
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--base", required=True, help="ALoDLM-1.7B, ALoDLM-8B, basil-1b, ldlm-1.3b-control-anneal-s1337, ...")
    ap.add_argument("--data", required=True, help="gsm8k-test, math500-test, humaneval-test, mbpp-test, gsm8k-train:START:N, wiki-validation:START:N[:SKIP]")
    ap.add_argument("--policies", required=True)
    ap.add_argument("--decode", help="decoding rule; defaults are in coal/names.py")
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--direct", action="store_true", help="Basil: answer without a thinking part")
    ap.add_argument("--teacher", help="a .texts.gz file written by this script; gold,k=3 for the data set's own solutions, written "
                    "from left to right, 3 per pass (for ALoDLM --decode sets the pace); order,k=4 for running text whose "
                    "tokens are written in a random order, 4 per pass")
    ap.add_argument("--against", help="Basil and LDLM with --teacher: also run this policy along and record how far the predictions at "
                    "all open positions are from its own")
    ap.add_argument("--prompt_len", type=int, default=256, help="running text: tokens given as the prompt")
    ap.add_argument("--batch", type=int, default=64, help="halved by itself when the memory runs out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def inputs(a, base):
    """ids, prompts, items to score or None, gold tokens, the pass that writes each of them"""
    if a.data.startswith("wiki"):
        rows = tasks.documents(a.data, base.chat.tok, a.prompt_len + a.max_new)
        ids = [i for i, _ in rows]
        when = tasks.random_order(ids, a.max_new // 32, 32, int(a.teacher.split("k=")[1]), a.seed)
        return ids, [d[:a.prompt_len] for _, d in rows], None, [d[a.prompt_len:] for _, d in rows], when
    items = tasks.questions(a.data)
    if not a.teacher:
        return [q.id for q in items], [base.chat.prompt(q) for q in items], items, None, None
    stop = min(base.chat.stop)
    if a.teacher.startswith("gold"):
        gold = [base.chat.encode(f"{q.solution}\n\nThe answer is \\boxed{{{q.gold}}}.") + [stop] for q in items]
        when = None
        if base.kind == "basil":                    # whole blocks: the model was trained to write padding after the stop token
            gold = [g + [base.chat.id["<|pad|>"]] * (-len(g) % 32) for g in gold]
            when = [[i % 32 // int(a.teacher.split("k=")[1]) for i in range(len(g))] for g in gold]
        return [q.id for q in items], [base.chat.prompt(q) for q in items], None, gold, when
    done = lambda r: r["finished"] if "finished" in r else r["length"] < len(r["tokens"]) if "length" in r else len(r["tokens"]) < a.max_new
    old = {r["id"]: r for r in io.load_texts(a.teacher) if r["tokens"] and done(r)}
    items = [q for q in items if q.id in old]
    gold = [old[q.id]["tokens"] for q in items]
    if base.kind == "alodlm":                       # the stop token belongs to the answer; for the others it is in the last block
        gold = [g + [stop] for g in gold]
    return [q.id for q in items], [base.chat.prompt(q) for q in items], None, gold, [old[q.id].get("when") for q in items]


def compute(a, base, policy, ids, prompts, gold, when):
    """Runs one policy over everything, longest prompts first, in batches that shrink when the memory runs out."""
    got, batch = [None] * len(ids), a.batch
    order = sorted(range(len(ids)), key=lambda j: (-len(prompts[j]), -len(gold[j]) if gold else 0))
    pick = lambda x, J: x and [x[j] for j in J]
    while order:
        J = order[:batch]
        eng = base.engine(policy, a.decode, a.max_new, a.against and resolve(a.base, a.against))
        try:
            res = base.generate(eng, pick(prompts, J), pick(ids, J), set() if a.data.startswith("wiki") else None, pick(gold, J), pick(when, J))
        except torch.OutOfMemoryError:
            eng = None
            torch.cuda.empty_cache()
            if batch <= 2:
                raise
            batch //= 2
            print(f"out of memory: batch {batch} from here on", flush=True)
            continue
        for j, r in zip(J, res):
            got[j] = r
        order = order[batch:]
    return got, eng.kv


def main(argv=None):
    a = arguments(argv)
    base = Base(a.base, a.device, not a.direct)
    a.decode = a.decode or DECODE[base.kind]
    ids, prompts, items, gold, when = inputs(a, base)
    if not ids:
        raise SystemExit("no usable question or text")
    forced, text = gold is not None, a.data.startswith("wiki")
    results, first = {}, None
    for name in a.policies.split(";"):
        policy, f = resolve(a.base, name), run_file(a.out, a.base, a.data, name, a.decode, a.teacher, a.seed, a.direct)
        if not f.exists():
            base.load(a.seed)
            t0 = time.time()
            got, kv = compute(a, base, policy, ids, prompts, gold, when)
            n = [min(r["length"] + (forced and not text), len(r["tokens"])) for r in got]      # the stop token is scored too
            d = {"base": a.base, "name": name, "policy": policy, "args": vars(a), "id": ids, "tokens": n, "finished": [int(r["finished"]) for r in got],
                 **{k: [r[k] for r in got] for k in ("passes", "layers", "work")}, "kv_copies": kv.copies,
                 "kv_bytes_per_token": kv.bytes_per_token(), "seconds": time.time() - t0, "env": io.environment(a.device)}
            if forced:
                d["nll"] = [sum(r["nll"][:k]) / k for r, k in zip(got, n)]
                d.update({k: [r[k] for r in got] for k in ("kl", "same") if k in got[0]})
                cuts = {}
                for r, k in zip(got, n):
                    for i, x in enumerate(r["nll"][:k]):
                        cuts.setdefault(i // 32, []).append(x)
                d["nll_by_block"] = [[k, len(v), sum(v) / len(v)] for k, v in sorted(cuts.items())]
            else:
                texts = [base.chat.decode(r["tokens"][:r["length"]]) for r in got]
                d["ok"] = tasks.score(items, texts, base.chat.need_box)
                keep = ("tokens", "length", "finished", "when")
                io.save_texts(f.with_suffix(".texts.gz"), [{"id": i, **{k: r[k] for k in keep if k in r}, "text": t}
                                                           for i, r, t in zip(ids, got, texts)])
            io.save(f, d)
        d = results[name] = json.loads(f.read_text())
        first = first or d
        print(io.line(d, first), flush=True)
    return results


if __name__ == "__main__":
    main()
