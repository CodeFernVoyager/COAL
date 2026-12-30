"""Speed and memory of cache policies. Run it on an otherwise idle GPU.

    python bench.py --base basil-1b --policies "standard;last-loop;coal" --batch 1,8,64 --out DIR

Every policy really answers the questions, so its own number of passes counts. Reported for each batch size: answer tokens
per second with and without the prompt, milliseconds per pass, KV memory and peak memory. One JSON per run goes to --out.
"""
import argparse
import json

import torch

from coal import io, tasks
from coal.bases import Base
from coal.methods import resolve
from coal.names import DECODE, bench_file


def arguments():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--data", default="gsm8k-test")
    ap.add_argument("--decode")
    ap.add_argument("--batch", default="1,8,64")
    ap.add_argument("--n", type=int, default=32, help="questions at batch size 1; larger batches run at least two full batches")
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--repeat", type=int, default=3, help="the whole measurement is repeated, policies interleaved")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def measure(base, policy, decode, items, b, max_new):
    """Answers the questions in batches of b, sorted by prompt length so that batches need little padding."""
    prompts = sorted(((base.chat.prompt(q), q.id) for q in items), key=lambda x: len(x[0]))
    cuda = base.device.startswith("cuda")
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    tokens = passes = steps = kv = 0
    prompt_seconds, t = 0.0, io.clock(base.device)
    for s in range(0, len(prompts), b):
        part = prompts[s:s + b]
        eng = base.engine(policy, decode, max_new)
        got = base.generate(eng, [p for p, _ in part], [i for _, i in part])
        tokens, passes = tokens + sum(r["length"] for r in got), passes + sum(r["passes"] for r in got)
        steps, prompt_seconds = steps + max(r["passes"] for r in got), prompt_seconds + eng.prompt_seconds
        kv = max(kv, eng.kv.allocated)
    return {"tokens": tokens, "passes": passes, "longest": steps, "seconds": io.clock(base.device) - t, "prompt_seconds": prompt_seconds,
            "kv_bytes": kv, "kv_copies": eng.kv.copies, "kv_bytes_per_token": eng.kv.bytes_per_token(),
            "peak_bytes": torch.cuda.max_memory_allocated() if cuda else 0}


def main():
    a = arguments()
    base = Base(a.base, a.device, not a.direct).load()
    decode, items, names = a.decode or DECODE[base.kind], tasks.questions(a.data), a.policies.split(";")
    for name in names:                                      # warm up every code path once
        measure(base, resolve(a.base, name), decode, items[:1], 1, 64)
    for k in range(a.repeat):
        for b in map(int, a.batch.split(",")):
            for name in names:
                policy, f = resolve(a.base, name), bench_file(a.out, a.base, a.data, name, decode, b, k)
                if not f.exists():
                    n = min(len(items), max(a.n, 2 * b))
                    try:
                        d = measure(base, policy, decode, items[:n], b, a.max_new)
                    except torch.OutOfMemoryError:
                        d = {"oom": True}
                        torch.cuda.empty_cache()
                    io.save(f, {"base": a.base, "name": name, "policy": policy, "batch": b, "n": n, "repeat": k, "args": vars(a),
                                "env": io.environment(a.device), **d})
                d = json.loads(f.read_text())
                print(f"{name:40s} batch {b:4d}  " + ("out of memory" if d.get("oom") else
                      f"{d['tokens'] / d['seconds']:8.1f} tokens/s  without prompt {d['tokens'] / (d['seconds'] - d['prompt_seconds']):8.1f}  "
                      f"{1000 * (d['seconds'] - d['prompt_seconds']) / d['longest']:7.2f} ms per pass  KV {d['kv_bytes'] / 1e9:6.2f} GB "
                      f"({d['kv_copies']} copies)  peak {d['peak_bytes'] / 1e9:6.2f} GB"), flush=True)


if __name__ == "__main__":
    main()
