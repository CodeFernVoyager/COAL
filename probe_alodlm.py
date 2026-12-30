"""ALoDLM: which loop's KV can a token read, and do its loops converge?

Texts are the model's own answers (a .texts.gz file of the standard decoder). At random cuts, everything left
of the cut is cached and the next 16 positions are unknown. Reported, by how many loops the unknown positions have run:
  map       loss of the next tokens when the cached part comes from loop w (or from the same loop, "matched")
  kv        the same after exchanging only K or only V between the first and the last loop's cache
  converge  how much the state and the prediction still change from one loop to the next
  right, skips   how often the prediction for the next position is the true token, or the one after it
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from coal import io, tasks
from coal.alodlm import ALoDLM

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--base", default="ALoDLM-1.7B")
ap.add_argument("--teacher", required=True, help="the .texts.gz of the standard decoder")
ap.add_argument("--data", default="gsm8k-train:0:1000")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--cuts", type=int, default=6)
ap.add_argument("--loops", type=int, default=12)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", required=True)
args = ap.parse_args()

W, dev = 16, args.device
folder = tasks.DATA / args.base
chat, m = tasks.QwenChat(folder), ALoDLM.load(folder, dev)
R, core = m.max_depth, list(m.stages["core"])
written = {r["id"]: r["tokens"] for r in io.load_texts(args.teacher)}
pairs = [(chat.prompt(q), written[q.id]) for q in tasks.questions(args.data) if len(written.get(q.id, [])) > W + 8][:args.n]
g = torch.Generator().manual_seed(0)
stat = {}                    # (kind, setting, loop) -> list of (B, W) losses or (B,) changes


def note(key, x):
    stat.setdefault(key, []).append(x.float().cpu())


def loss(feat, y):
    return F.cross_entropy(F.linear(feat, m.head).float().flatten(0, 1), y.flatten(), reduction="none").view(y.shape)


@torch.inference_mode()
def cache(ids):
    """KV of every layer and loop for the whole text: kv[i][r] = (k, v); layers outside the core have one entry."""
    B, L = ids.shape
    rope = m.rope(torch.arange(L, device=dev)[None].expand(B, -1))
    tri = torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None, None].repeat(1, 1, m.group, 1).expand(B, -1, -1, -1)
    kv = [[] for _ in m.layers]

    def run(i, x):
        def keep(k, v):
            kv[i].append((k, v))
            return k, v
        return m.layer(i, x, rope, keep, tri)
    x = m.embed(ids)
    for i in m.stages["prelude"]:
        x = run(i, x)
    for _ in range(R):
        for i in core:
            x = run(i, x)
        y = x
        for i in m.stages["coda"]:
            kv[i].clear()
            y = run(i, y)
        x = m.rms(x, m.norm)
    return kv


@torch.inference_mode()
def read(ids, kv, cut, planes, tag, loops, converge=False):
    """Run `loops` loops over 16 unknown positions at `cut`. planes(r) -> (loop of K, loop of V) of the cached part."""
    B, L = len(cut), int(cut.max())
    pos = cut[:, None] + torch.arange(W, device=dev)
    y = ids.gather(1, pos)
    rope = m.rope(pos)
    old = (torch.arange(L, device=dev)[None] < cut[:, None])[:, None].expand(-1, W, -1)
    mask = torch.cat([old, torch.ones(B, W, W, dtype=torch.bool, device=dev).tril()], 2)[:, None].repeat(1, 1, m.group, 1)

    def run(i, x, a, b):
        n = len(kv[i])
        K, V = kv[i][min(a, n - 1)][0][:, :, :L], kv[i][min(b, n - 1)][1][:, :, :L]
        return m.layer(i, x, rope, lambda k, v: (torch.cat([K, k], 2), torch.cat([V, v], 2)), mask)
    x, before = m.embed(torch.full_like(pos, m.mask_id)), None
    for i in m.stages["prelude"]:
        x = run(i, x, 0, 0)
    for r in range(loops):
        a, b = planes(r)
        for i in core:
            x = run(i, x, a, b)
        z = x
        for i in m.stages["coda"]:
            z = run(i, z, 0, 0)
        f, x = m.rms(z, m.norm), m.rms(x, m.norm)
        note((*tag, r + 1), loss(f, y))
        top = F.linear(f[:, 0], m.head).float().argmax(-1)
        note(("right", tag[1], r + 1), top == y[:, 0])
        note(("skips", tag[1], r + 1), (top == y[:, 1]) & (top != y[:, 0]))
        if converge:
            lp = F.linear(f[:, :4], m.head).float().log_softmax(-1)
            if before is not None:
                h0, lp0 = before
                note(("state change", tag[1], r + 1), ((x - h0).float().norm(dim=-1) / h0.float().norm(dim=-1))[:, :4].mean(1))
                note(("top token changes", tag[1], r + 1), (lp.argmax(-1) != lp0.argmax(-1)).float().mean(1))
                note(("KL", tag[1], r + 1), (lp.exp() * (lp - lp0)).sum(-1).mean(1))
            before = x, lp


for s in range(0, len(pairs), args.batch):
    part = pairs[s:s + args.batch]
    n = max(len(p) + len(a) for p, a in part)
    ids = torch.zeros(len(part), n, dtype=torch.long)
    for b, (p, a) in enumerate(part):
        ids[b, :len(p) + len(a)] = torch.tensor(p + a)
    ids = ids.to(dev)
    kv = cache(ids)
    for c in range(args.cuts):
        cut = torch.tensor([len(p) + int(torch.randint(0, len(a) - W, (1,), generator=g)) for p, a in part], device=dev)
        read(ids, kv, cut, lambda r: (min(r, R - 1),) * 2, ("map", "matched"), args.loops, converge=True)
        for w in range(R):
            read(ids, kv, cut, lambda r: (w, w), ("map", f"loop {w + 1}"), args.loops, converge=w == R - 1)
        read(ids, kv, cut, lambda r: (0, R - 1), ("kv", "first K, last V"), 4)
        read(ids, kv, cut, lambda r: (R - 1, 0), ("kv", "last K, first V"), 4)
    print(f"{s + len(part)}/{len(pairs)}", flush=True)

res = {}
for (kind, name, r), xs in stat.items():
    x = torch.cat(xs)
    if x.dim() == 2:
        for part, col in (("next token", x[:, :1]), ("tokens 2-4", x[:, 1:4]), ("tokens 5-16", x[:, 4:])):
            res.setdefault(f"{kind} | {part}", {}).setdefault(name, {})[r] = col.mean().item()
        res.setdefault(f"{kind} | next token, per window", {}).setdefault(name, {})[r] = x[:, 0].tolist()
    else:
        res.setdefault(kind, {}).setdefault(name, {})[r] = x.mean().item()
io.save(Path(args.out), {"args": vars(args), "windows": len(pairs) * args.cuts, "result": res, "env": io.environment(dev)})
for title, table in res.items():
    if "per window" in title:
        continue
    print(f"\n{title}   (columns: loops the reading tokens have run)")
    for name, row in table.items():
        print(f"  {name:18s}", " ".join(f"{r}:{v:.3f}" for r, v in row.items()))
