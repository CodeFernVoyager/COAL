"""What more loops do to a token that is already known, in any base.

    python probe_drift.py --base basil-1b --data gsm8k-train:0:64 --out DIR/drift.json

Questions with their worked solutions are encoded once, with one KV copy per loop. For every number of loops:
  cosine, distance   between the K (or V) of this loop and those of the last one, averaged over tokens, heads and looped layers
  own, next          how often the output head, put on the token's state, names the token itself or the one after it
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from coal import io, tasks
from coal.bases import Base
from coal.block import BlockEngine, Decode, Policy
from coal.names import DECODE

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--base", required=True)
ap.add_argument("--data", default="gsm8k-train:0:64")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", required=True)
a = ap.parse_args()


class Encoder(BlockEngine):
    """Keeps the last hidden state of the text."""

    def _forward(self, rows, parts, phase):
        super()._forward(rows, parts, phase)
        self.text = parts[0]


def block_model(texts, ids):
    """Text on the right. Yields KV copies of every looped layer, (K or V, loops, B, heads, columns, d), then the logits after
    1, 2, ... loops."""
    m, P = base.model, max(map(len, texts))
    for n in range(1, loops + 1):
        eng = Encoder(m, Policy("matched", S=loops, write=n), Decode.parse(DECODE[base.kind], 32), noise=base.noise)
        eng.prefill(texts, ids)
        yield m.logits(m.features(eng.text.y, eng.text.ctx))
    core = eng.kv.data["core"]
    yield [torch.stack([torch.stack([plane[i][j][:, :, :P] for plane in core]) for j in (0, 1)]) for i in range(len(core[0]))]


def alodlm(texts, ids):
    """Text on the left; the same as above."""
    m, (B, P) = base.model, ids.shape
    rope = m.rope(torch.arange(P, device=a.device)[None].expand(B, -1))
    tri = torch.ones(P, P, dtype=torch.bool, device=a.device).tril()[None, None].repeat(1, 1, m.group, 1).expand(B, -1, -1, -1)
    kept = {i: [] for i in range(len(m.layers))}

    def run(i, x):
        return m.layer(i, x, rope, lambda k, v: kept[i].append(torch.stack([k, v])) or (k, v), tri)
    x = m.embed(ids)
    for i in m.stages["prelude"]:
        x = run(i, x)
    for _ in range(loops):
        for i in m.stages["core"]:
            x = run(i, x)
        y = x
        for i in m.stages["coda"]:
            y = run(i, y)
        yield F.linear(m.rms(y, m.norm), m.head).float()
        x = m.rms(x, m.norm)
    yield [torch.stack(kept[i], 1) for i in m.stages["core"]]


base = Base(a.base, a.device).load()
loops = {"alodlm": 4, "basil": 4, "ldlm": 8}[base.kind]
items, total, n, said = tasks.questions(a.data), {}, 0, torch.zeros(2, loops, dtype=torch.double)
for s in range(0, len(items), a.batch):
    part = items[s:s + a.batch]
    texts = [base.chat.encode(f"{q.text}\n{q.solution}") if base.kind != "ldlm" else base.chat.tok.encode(f"{q.text}\n{q.solution}").ids for q in part]
    P, left = max(map(len, texts)), base.kind == "alodlm"
    ids = torch.zeros(len(texts), P, dtype=torch.long)
    ok = torch.zeros(len(texts), P, dtype=torch.bool)
    for b, t in enumerate(texts):
        span = slice(0, len(t)) if left else slice(P - len(t), P)
        ids[b, span], ok[b, span] = torch.tensor(t), True
    ids, ok = ids.to(a.device), ok.to(a.device)
    with torch.inference_mode():
        *logits, copies = alodlm(texts, ids) if left else block_model(texts, [q.id for q in part])
        both = ok[:, :-1] & ok[:, 1:]
        for r, x in enumerate(logits):
            top = x.argmax(-1)[:, :-1]
            said[:, r] += torch.stack([(top == ids[:, k:P - 1 + k])[both].double().sum() for k in (0, 1)]).cpu()
        for x in copies:
            x = x.float()
            last = x[:, -1:]
            mask = ok[None, None, :, None].float()
            for name, v in (("cosine", torch.cosine_similarity(x, last.expand_as(x), dim=-1)),
                            ("distance", (x - last).norm(dim=-1) / last.norm(dim=-1))):
                total[name] = total.get(name, 0) + (v * mask).sum((2, 3, 4)) / x.shape[3]
            n += mask.sum()
        tokens = both.sum().item()
    total["tokens"] = total.get("tokens", 0) + tokens
tokens = total.pop("tokens")
res = {name: {kv: [round(float(z), 4) for z in x[j] / n] for j, kv in enumerate("KV")} for name, x in total.items()}
res["readout"] = {name: [round(float(z), 4) for z in x / tokens] for name, x in zip(("own", "next"), said)}
io.save(Path(a.out), {"base": a.base, "args": vars(a), "result": res, "env": io.environment(a.device)})
for name, x in res.items():
    for k, v in x.items():
        print(f"{a.base}  {name} {k}, by loop:", v, flush=True)
