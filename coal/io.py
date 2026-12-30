"""Result files and paired statistics."""
import gzip
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def clock(device):
    """Seconds, after the GPU has finished everything it was given."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return time.perf_counter()


def environment(device):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    cuda = str(device).startswith("cuda")
    return {"commit": commit, "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(device) if cuda else "cpu", "time": time.strftime("%F %T")}


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def save_texts(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_texts(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def paired(a, b, n=10000, seed=0):
    """Mean of a - b over paired items with a 95% bootstrap interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    g = np.random.default_rng(seed)
    m = np.concatenate([d[g.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(n // 500)])
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def line(d, base):
    """One result against the baseline, for the log."""
    forced = "nll" in d
    key, scale = ("nll", 1) if forced else ("ok", 100)
    diff, lo, hi = (scale * x for x in paired(d[key], base[key]))
    tokens, n = sum(d["tokens"]), len(d["id"])
    layers, work = (sum(x[1] for x in d[k]) / tokens for k in ("layers", "work"))
    gap = f"KL {sum(d['kl']) / n:.3f}  same top token {100 * sum(d['same']) / n:.1f}%  " if "kl" in d else ""
    return (f"{d['name']:48s} {'loss' if forced else 'acc '} {scale * sum(d[key]) / n:7.3f}  diff {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  {gap}"
            f"per token: {sum(d['passes']) / tokens:.3f} passes, {layers:.2f} layers, {work:.0f} layer x token  KV copies {d['kv_copies']}  "
            f"{tokens / n:.0f} tokens, {100 * sum(d['finished']) / n:.0f}% finished  {d['seconds']:.0f}s")
