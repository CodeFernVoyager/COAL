"""Which positions should go on from the state the last pass left them in, and which should start again? (Basil and LDLM)

    python probe_restart.py --base basil-1b --data gsm8k-test:0:100 --teacher FILE.texts.gz --out DIR/restart.json

Fixed answers are written in a fixed order. At every pass the block is run three ways for a few loops: every position goes on
("carried"), every position starts from noise ("noise"), or only the tokens the last pass has written do ("selective"). Each
is compared with many loops from noise:
  prediction  KL divergence at the positions still open, over all passes and by how surprising the tokens were that the last
              pass has written (the sum of their -log p), and the loss there
  state, K, V relative distance of the loop state, and of the keys and values in the looped layers, for the positions still
              open, the tokens just written, and those written earlier
"""
import argparse
from pathlib import Path

import torch

from run import arguments, inputs
from coal import io
from coal.bases import Base
from coal.block import FIRST, BlockEngine, Decode, Policy
from coal.names import DECODE

STARTS, LOOPS, GROUPS = ("carried", "selective", "noise"), (1, 2, 4), ("open", "just written", "written earlier")
SURPRISE = (0.1, 0.3, 1.0, 3.0, 10.0)                  # limits of the groups of passes, in nats


class Probe(BlockEngine):
    """One deep KV copy, and `S` loops from noise at every pass. The short runs happen just before the real one, whose KV and
    states replace theirs."""

    def _look(self, k, R, part):
        """What a run left: log-probabilities, state, and the looped layers' K and V of block k."""
        a = self.P + k * self.Bk
        kv = [torch.stack([pair[j][R, :, a:a + self.Bk].float().transpose(1, 2).flatten(2) for pair in self.kv.data["core"][0]]) for j in (0, 1)]
        lp = self.m.logits(self.m.features(part.y, part.ctx[:, :1])).float().log_softmax(-1)
        return lp, {"state": part.h.float()[None], "K": kv[0], "V": kv[1]}

    def _pass(self, k, t, rows, *flags):
        R, a, seen = slice(None) if rows is None else rows, self.P + k * self.Bk, {}
        open_, when = self.open[R].clone(), self.when[R, a:a + self.Bk].clone()
        groups = dict(zip(GROUPS, (open_, ~open_ & (when == t - 1), ~open_ & (when < t - 1))))
        latent = self.y[R] if self.m.has_latent and t else None
        noise = self.noise.state(self.items[R], k, FIRST + t, self.Bk)

        def run(h, loops):
            part = self._block(k, R, h, loops, written=self.n[R])
            part.latent = latent
            self._forward(rows, [part], "denoise")
            return self._look(k, R, part)
        if t:
            old, after = self.h[R].clone(), torch.bucketize(self.news[R], torch.tensor(SURPRISE, device=self.m.device))
            for b in range(len(SURPRISE) + 1):
                self._add(("all", 0, "share of passes", f"surprise {b}"), (after == b).float())
            start = {"carried": old, "selective": torch.where(groups["just written"][..., None], noise, old), "noise": noise}
            for s in STARTS:
                for n in LOOPS:
                    seen[s, n] = run(start[s].clone(), n)
            goal_lp, goal = run(noise.clone(), self.p.S)
            for key, (lp, got) in seen.items():
                kl = (goal_lp.exp() * (goal_lp - lp)).sum(-1)
                self._add((*key, "KL", "open"), kl[open_])
                for b in range(len(SURPRISE) + 1):
                    self._add((*key, "KL", f"surprise {b}"), kl[open_ & (after == b)[:, None]])
                self._add((*key, "loss", "open"), -lp.gather(2, self.gold[R, a:a + self.Bk, None])[..., 0][open_])
                for what, x in got.items():
                    d = ((x - goal[what]).norm(dim=-1) / goal[what].norm(dim=-1)).mean(0)
                    for g, w in groups.items():
                        self._add((*key, what, g), d[w])
        super()._pass(k, t, rows, *flags)

    def _add(self, key, x):
        total, count = self.sums.get(key, (0.0, 0))
        self.sums[key] = total + x.sum().item(), count + x.numel()


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--many", type=int, default=16, help="loops of the run the others are compared with")
    mine, rest = ap.parse_known_args()
    a = arguments([*rest, "--policies", "", "--out", mine.out])
    base = Base(a.base, a.device, not a.direct).load(a.seed)
    ids, prompts, _, gold, when = inputs(a, base)
    policy, decode, sums = Policy.parse(f"single,S={mine.many},write={mine.many}"), Decode.parse(a.decode or DECODE[base.kind], a.max_new), {}
    order = sorted(range(len(ids)), key=lambda j: -len(prompts[j]))
    for s in range(0, len(ids), a.batch):
        J, eng = order[s:s + a.batch], Probe(base.model, policy, decode, noise=base.noise)
        eng.sums = sums
        eng.generate([prompts[j] for j in J], [ids[j] for j in J], (), [gold[j] for j in J], [when[j] for j in J])
        print(f"{s + len(J)}/{len(ids)}", flush=True)
    res = {}
    for (start, n, what, group), (total, count) in sums.items():
        res.setdefault(f"{what} | {group}", {}).setdefault(start, {})[n] = total / max(1, count)
    io.save(Path(mine.out), {"base": a.base, "args": {**vars(a), "many": mine.many}, "result": res, "env": io.environment(a.device)})
    for title, x in res.items():
        print(f"{title:26s}", "   ".join(f"{start} " + " ".join(f"{n}:{v:.3f}" for n, v in y.items()) for start, y in x.items()))


if __name__ == "__main__":
    main()
