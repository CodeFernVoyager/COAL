"""Adaptive window decoding for ALoDLM with configurable KV copies and loop-state carry.

The released decoder works on a window: tokens written but not yet cached ("observed"), then 16 unknown positions. An
outer step runs up to 4 loops over the window; tokens are written between loops. At the end of the step the leading
observed tokens go to the cache, and every unknown position restarts from the mask embedding.

Rows of a batch are independent: each row has its own window and its own loop index, so a row's output does not depend
on the batch it is in.

Policy (see `Policy`): how many KV copies the looped layers keep, how many loops the prompt gets, and what happens to the
state of unknown positions when a new outer step starts.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from coal.io import clock


@dataclass(frozen=True)
class Policy:
    planes: str = "matched"    # copies of the looped layers' KV: "matched" one per loop, "first" loop 1 + a shared one,
                               # "single" one, of the last loop
    upto: int = 0              # no KV of later loops than this enter the cache, so the prompt also stops there (0: no limit)
    prefill: int = 0           # loops over the prompt (0: the model's maximum)
    depth: int = 0             # most loops in one outer step (0: the model's maximum)
    carry: str = "none"        # state of unknown positions at a new outer step: "none" restart (released decoder), "step" keep

    @staticmethod
    def parse(text):
        """"single,upto=2" """
        planes, *rest = text.split(",")
        kw = dict(x.split("=") for x in rest)
        return Policy(planes, **{k: v if k == "carry" else int(v) for k, v in kw.items()})


@dataclass(frozen=True)
class Decode:
    mode: str = "left1"        # "left1": write the leftmost unknown token after every loop; "entropy": all below tau;
                               # "leftk": the k leftmost ones, for teacher-forced tests
    k: int = 1
    q: float = 0.4             # end the outer step once the unknown positions' mean exit probability reaches q
    tau: float = 0.4
    window: int = 16
    max_new: int = 1024

    @staticmethod
    def parse(text, max_new):
        mode, *rest = text.split(",")
        kw = {k: int(v) if k in ("k", "window") else float(v) for k, v in (x.split("=") for x in rest)}
        return Decode(mode, max_new=max_new, **kw)


class Store:
    """KV of all layers: (planes, B, heads, columns, head_dim). Row b holds valid entries in columns < base[b]. Columns are
    added when an answer needs them, up to `most`."""
    STEP = 512

    def __init__(self, m, B, start, most, planes):
        self.m, self.n, self.most = m, planes, most
        self.L = L = min(start + self.STEP, most)
        core = set(m.stages["core"])
        self.k, self.v = [], []
        for i in range(len(m.layers)):
            shape = (planes if i in core else 1, B, m.HK, L, m.hd)
            self.k.append(torch.zeros(shape, dtype=m.dtype, device=m.device))
            self.v.append(torch.zeros(shape, dtype=m.dtype, device=m.device))
        self.allocated = B * L * self.bytes_per_token()

    def reserve(self, L):
        if L > self.L:
            more = min(max(L, self.L + self.STEP), self.most) - self.L
            for x in (self.k, self.v):
                for i in range(len(x)):
                    x[i] = torch.cat([x[i], x[i].new_zeros(*x[i].shape[:3], more, x[i].shape[4])], 3)
            self.L += more
            self.allocated = max(self.allocated, x[0].shape[1] * self.L * self.bytes_per_token())

    @property
    def copies(self):
        return sum(k.shape[0] for k in self.k)

    def bytes_per_token(self):
        return sum(2 * k.shape[0] * k.shape[2] * k.shape[4] * k.element_size() for k in self.k)

    def keep_rows(self, idx):
        for i in range(len(self.k)):
            self.k[i], self.v[i] = self.k[i][:, idx], self.v[i][:, idx]

    def bind(self, i, plane, L, T):
        """Attention callback of layer i. The window's KV are parked right of every row's cached part. `plane`: one
        index for all rows, or a tensor with one per row (then the cached part is copied together)."""
        K, V = self.k[i], self.v[i]
        if not torch.is_tensor(plane):
            K, V = K[plane], V[plane]

            def kv(k, v):
                K[:, :, L:L + T], V[:, :, L:L + T] = k, v
                self.last = k, v
                return K[:, :, :L + T], V[:, :, :L + T]
        else:
            row = torch.arange(K.shape[1], device=K.device)

            def kv(k, v):
                self.last = k, v
                return torch.cat([K[plane, row, :, :L], k], 2), torch.cat([V[plane, row, :, :L], v], 2)
        return kv


class WindowEngine:
    def __init__(self, model, policy, decode, eos):
        self.m, self.p, self.c = model, policy, decode
        self.eos = torch.tensor(sorted(eos), device=model.device)
        self.D = policy.depth or model.max_depth
        self.upto = policy.upto or model.max_depth
        self.R = min(policy.prefill or model.max_depth, self.upto)
        self.planes = {"matched": max(min(self.D, self.upto), self.R), "first": 2, "single": 1}[policy.planes]
        self.penalty = decode.tau * 0.05

    def plane_of(self, depth):
        return depth.clamp_max(self.planes - 1)

    # ---- prompt ----------------------------------------------------------------------------------
    @torch.inference_mode()
    def prefill(self, prompts, gold=None):
        """gold: true answers for teacher forcing. Then these are written instead of the predictions, and the loss of
        every token at the moment it is written is recorded, together with the loop that wrote it."""
        m, dev = self.m, self.m.device
        B, P = len(prompts), max(map(len, prompts))
        cap = P + (self.c.max_new if gold is None else max(map(len, gold))) + 3 * self.c.window
        self.limit = torch.full((B,), self.c.max_new, device=dev)
        self.gold = None
        if gold is not None:
            self.limit = torch.tensor([len(g) for g in gold], device=dev)
            self.gold = torch.full((B, cap), m.mask_id, device=dev)
            for b, (t, g) in enumerate(zip(prompts, gold)):
                self.gold[b, len(t):len(t) + len(g)] = torch.tensor(g, device=dev)
            self.nll = torch.zeros(B, cap, device=dev)
            self.at_loop = torch.zeros(B, cap, dtype=torch.long, device=dev)
        ids = torch.full((B, cap), m.mask_id)
        for b, t in enumerate(prompts):
            ids[b, :len(t)] = torch.tensor(t)
        self.ids = ids.to(dev)
        self.P = torch.tensor([len(t) for t in prompts], device=dev)
        self.base, self.wend = self.P.clone(), self.P.clone()
        self.com = torch.arange(cap, device=dev)[None] < self.P[:, None]
        self.kv = Store(m, B, P, cap, self.planes)
        self.row = torch.arange(B, device=dev)
        rope = m.rope(torch.arange(P, device=dev)[None].expand(B, -1))
        tri = torch.ones(P, P, dtype=torch.bool, device=dev).tril()[None, None].repeat(1, 1, m.group, 1).expand(B, -1, -1, -1)
        plain = lambda i: self.kv.bind(i, 0, 0, P)
        x = m.embed(self.ids[:, :P])
        for i in m.stages["prelude"]:
            x = m.layer(i, x, rope, plain(i), tri)
        for r in range(self.R):
            for i in m.stages["core"]:
                x = m.layer(i, x, rope, lambda k, v, i=i: self._prompt_kv(i, r, k, v), tri)
            y = x
            if r == self.R - 1:                      # only the last coda pass is read by later tokens
                for i in m.stages["coda"]:
                    y = m.layer(i, y, rope, plain(i), tri)
            x = m.rms(x, m.norm)
        # state of the rows
        M = 2 * self.c.window + 1
        z = lambda dtype: torch.zeros(B, M, dtype=dtype, device=dev)
        self.perm, self.cm, self.tk, self.sv = z(torch.long), z(torch.bool), z(torch.long), z(torch.float32)
        self.nobs = torch.zeros(B, dtype=torch.long, device=dev)
        self.nwin, self.lead, self.dep = self.nobs.clone(), self.nobs.clone(), self.nobs.clone()
        self.H = torch.zeros(B, cap, m.d, dtype=m.dtype, device=dev)
        self.E = torch.zeros(B, M, m.d, dtype=m.dtype, device=dev)
        self.age = torch.zeros(B, cap, dtype=torch.long, device=dev)
        self.loops, self.steps = self.nobs.clone(), self.nobs.clone()
        self.by_loop = torch.zeros(B, self.D, dtype=torch.long, device=dev)
        n = {k: len(v) for k, v in m.stages.items()}
        self.prompt_layers = n["prelude"] + self.R * n["core"] + n["coda"]
        self.layers, self.work = self.nobs.clone(), self.nobs.clone()          # sequential layer calls, layer calls x tokens

    def _prompt_kv(self, i, r, k, v):
        P = k.shape[2]
        lo = self.planes - 1 if (r and self.p.planes == "first") else min(r, self.planes - 1)
        hi = self.planes if r == self.R - 1 or (r == 0 and self.p.planes == "first") else lo + 1
        self.kv.k[i][lo:hi, :, :, :P], self.kv.v[i][lo:hi, :, :, :P] = k, v       # the last loop fills deeper planes
        return k, v

    # ---- one loop over all windows -----------------------------------------------------------------
    @torch.inference_mode()
    def step(self):
        """One loop for every row. Returns the mask of rows that had already finished (they do nothing)."""
        m, p, c, dev = self.m, self.p, self.c, self.m.device
        B, W, M = len(self.P), c.window, self.perm.shape[1]
        slot = torch.arange(M, device=dev)[None]
        new = self.dep == 0
        # ---- rows at the start of an outer step: find the window
        col = (self.base[:, None] + slot).clamp_max(self.ids.shape[1] - 1)
        inside = col < self.wend[:, None]
        com = self.com.gather(1, col) & inside
        lead = com.long().cumprod(1).sum(1)
        n = self.base - self.P
        is_eos = torch.isin(self.ids.gather(1, col), self.eos) & (slot < lead[:, None])
        over = new & ((n + lead >= self.limit) | (is_eos.any(1) & (self.gold is None)))
        first_eos = torch.where(is_eos.any(1), is_eos.long().argmax(1), lead)
        self.length = torch.where(over, torch.minimum(n + (torch.minimum(lead, first_eos) if self.gold is None else lead), self.limit), self.length)
        self.over = self.over | over
        new = new & ~self.over
        grow = self.base + lead + torch.minimum(torch.full_like(n, W), self.limit - n - lead)
        self.wend = torch.where(new, torch.maximum(self.wend, grow), self.wend)
        inside = col < self.wend[:, None]
        com = self.com.gather(1, col) & inside
        order = (slot + (~com) * M + (~inside) * 4 * M).argsort(1)
        pick = lambda a, b: torch.where(new[:, None] if a.dim() == 2 else new, a, b)
        self.perm = pick(col.gather(1, order), self.perm)
        self.nobs, self.nwin, self.lead = pick(com.sum(1), self.nobs), pick(inside.sum(1), self.nwin), pick(lead, self.lead)
        self.cm, self.tk, self.sv = pick(self.cm & False, self.cm), pick(self.tk * 0, self.tk), pick(self.sv * 0 + 1, self.sv)
        live = ~self.over
        self.steps += new
        T = int(torch.where(live, self.nwin, 0).max())
        if T == 0:
            return self.over
        # scratch columns start right of everything any row has cached or is about to cache in this outer step
        L = int(torch.where(live, self.base + self.lead, 0).max())
        self.kv.reserve(L + T)
        pos, i_ = self.perm[:, :T], slot[:, :T]
        valid = (i_ < self.nwin[:, None]) & live[:, None]
        unknown = valid & (i_ >= self.nobs[:, None])
        # ---- the loop's attention mask and positions
        at = pos[..., None].expand(-1, -1, m.d)
        eye = torch.eye(T, dtype=torch.bool, device=dev)[None]
        tri = torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None] & valid[:, None] | eye
        mask = torch.cat([(torch.arange(L, device=dev)[None] < self.base[:, None])[:, None].expand(-1, T, -1), tri], 2)
        mask = mask[:, None].repeat(1, 1, m.group, 1)
        rope = m.rope(pos)
        lead_rows = (i_ < self.lead[:, None]) & live[:, None]
        rb, ri = lead_rows.nonzero(as_tuple=True)
        self.save = rb, ri, pos[rb, ri]
        ran = {}
        # ---- what a token that starts from scratch enters the core with: its embedding, through the prelude if any
        if bool(new.any()):
            y = m.embed(torch.where(unknown, m.mask_id, self.ids.gather(1, pos)))
            for i in m.stages["prelude"]:
                y = m.layer(i, y, rope, self.kv.bind(i, 0, L, T), mask)
                ran[i] = self.kv.last
            self.E[:, :T] = torch.where(new[:, None, None], y, self.E[:, :T])
        fresh = self.E[:, :T]
        # ---- the state every token enters this loop with
        h, age = self.H.gather(1, at), self.age.gather(1, pos)
        restart = new[:, None] & ~unknown
        open_ = unknown & ~self.cm[:, :T]
        cold = new[:, None] & unknown if p.carry == "none" else open_ & (age == 0)
        h = torch.where((restart | cold)[..., None], fresh, h)
        age = torch.where(cold, 0, age)
        # ---- the loop itself
        same = self.planes == 1 or bool((self.dep[live] == self.dep[live][0]).all())
        plane = int(self.plane_of(self.dep[live][0])) if same else self.plane_of(self.dep)
        for i in m.stages["core"]:
            h = m.layer(i, h, rope, self.kv.bind(i, plane, L, T), mask)
            ran[i] = self.kv.last
        y = h
        for i in m.stages["coda"]:
            y = m.layer(i, y, rope, self.kv.bind(i, 0, L, T), mask)
            ran[i] = self.kv.last
        layers = new * len(m.stages["prelude"]) + live * (len(m.stages["core"]) + len(m.stages["coda"]))
        self.layers += layers
        self.work += layers * self.nwin
        state, feat = m.rms(h, m.norm), m.rms(y, m.norm)
        self.loops += live
        # ---- write tokens
        off = (pos - self.perm.gather(1, self.nobs[:, None].clamp_max(M - 1)))                # distance from the first unknown
        adj = None
        if c.mode == "left1" and self.gold is None:            # only one row of logits is needed
            j = open_.long().argmax(1)
            pred = torch.zeros_like(pos).scatter_(1, j[:, None], F.linear(feat[self.row, j], m.head).float().argmax(-1)[:, None])
            write = torch.zeros_like(open_).scatter_(1, j[:, None], True) & open_
        else:
            near = open_ & (open_.long().cumsum(1) <= (1 if c.mode == "left1" else c.k)) if c.mode != "entropy" else open_
            ob, oi = near.nonzero(as_tuple=True)
            lp = F.linear(feat[ob, oi], m.head).float().log_softmax(-1)
            pred = torch.zeros_like(pos)
            pred[ob, oi] = lp.argmax(-1)
            write = near
            if c.mode == "entropy":
                ent = torch.full(pos.shape, float("inf"), device=dev)
                ent[ob, oi] = -(lp.exp() * lp).sum(-1)
                adj = ent + off * self.penalty
                write = (adj < c.tau) & open_
            if self.gold is not None:
                pred = self.gold.gather(1, pos)
                loss = torch.zeros(pos.shape, device=dev)
                loss[ob, oi] = -lp.gather(1, pred[ob, oi][:, None])[:, 0]
        haz = m.hazard(feat, self.dep.clamp_max(m.max_depth - 1))
        self.sv[:, :T] = torch.where(unknown, self.sv[:, :T] * (1 - haz), self.sv[:, :T])
        self.tk[:, :T] = torch.where(write, pred, self.tk[:, :T])
        self.cm[:, :T] |= write
        left = unknown & ~self.cm[:, :T]
        exit_mass = ((1 - self.sv[:, :T]) * left).sum(1) / left.sum(1).clamp_min(1)
        stop = live & ((self.dep == self.D - 1) | ~left.any(1) | (exit_mass >= c.q))
        if adj is not None:                                    # nothing passed the threshold: write the most confident token
            force = stop & ~self.cm.any(1)
            j = adj.argmin(1, keepdim=True)
            pick1 = torch.zeros_like(write).scatter_(1, j, True) & force[:, None]
            self.tk[:, :T] = torch.where(pick1, pred, self.tk[:, :T])
            self.cm[:, :T] |= pick1
            write = write | pick1
        if self.gold is not None:
            w = write & live[:, None]
            self.nll.scatter_(1, pos, torch.where(w, loss, self.nll.gather(1, pos)))
            self.at_loop.scatter_(1, pos, torch.where(w, self.dep[:, None], self.at_loop.gather(1, pos)))
        self.by_loop.scatter_add_(1, self.dep[:, None], (write & live[:, None]).sum(1, keepdim=True))
        # ---- keep the KV of the leading observed tokens
        self._save(ran, stop, new)
        # ---- state for the next loop: a token written now continues from its embedding
        nxt = torch.where((write & ~stop[:, None])[..., None], m.embed(self.tk[:, :T]), state)
        self.H.scatter_(1, at, torch.where(valid[..., None], nxt, self.H.gather(1, at)))
        self.age.scatter_(1, pos, torch.where(valid, torch.where(left, age + 1, 0), self.age.gather(1, pos)))
        # ---- end of an outer step: written tokens become observed, the leading ones are cached
        done = (self.cm[:, :T] & stop[:, None] & valid)
        self.ids.scatter_(1, pos, torch.where(done, self.tk[:, :T], self.ids.gather(1, pos)))
        self.com.scatter_(1, pos, done | self.com.gather(1, pos))
        self.base = torch.where(stop, self.base + self.lead, self.base)
        self.dep = torch.where(stop, 0, self.dep + live)
        return self.over

    def _save(self, ran, stop, new):
        """Copy the leading tokens' KV into the cache: to the plane of this loop, and to all deeper ones if the row's
        outer step ends here. The prelude's KV are valid only for rows that ran it, at the start of an outer step."""
        rb, ri, col = self.save
        if not len(rb):
            return
        first, kept = new[rb].nonzero().flatten(), self.dep[rb] < self.upto
        at, groups = self.plane_of(self.dep)[rb], []
        for q in range(self.planes):
            w = (at == q) | (stop[rb] & (at < q))
            if self.p.planes == "first" and q == 1:
                w = w | (at == 0)
            groups.append((w & kept).nonzero().flatten())
        for i, (k, v) in ran.items():
            K, V = self.kv.k[i], self.kv.v[i]
            kk, vv = k[rb, :, ri], v[rb, :, ri]
            parts = groups if K.shape[0] > 1 else [first] if i in self.m.stages["prelude"] else [kept.nonzero().flatten()]
            for q, w in enumerate(parts):
                K[q][rb[w], :, col[w]], V[q][rb[w], :, col[w]] = kk[w], vv[w]

    def keep_rows(self, idx):
        for n in (("gold", "nll", "at_loop") if self.gold is not None else ()) + ("limit", "ids", "P", "base", "wend", "com", "perm", "cm", "tk", "sv", "nobs", "nwin", "lead", "dep", "H", "E", "age",
                  "loops", "steps", "by_loop", "layers", "work", "over", "length"):
            setattr(self, n, getattr(self, n)[idx])
        self.row = torch.arange(len(self.P), device=self.m.device)
        self.kv.keep_rows(idx)

    # ---- whole answers -----------------------------------------------------------------------------
    @torch.inference_mode()
    def generate(self, prompts, compact=0.8, gold=None):
        """Returns one dict per prompt: tokens, loops, outer steps, and how many tokens each loop index wrote. With
        `gold`, also the loss of every token and the loop index that wrote it."""
        self.over = torch.zeros(len(prompts), dtype=torch.bool, device=self.m.device)
        self.length = torch.zeros(len(prompts), dtype=torch.long, device=self.m.device)
        t = clock(self.m.device)
        self.prefill(prompts, gold)
        self.prompt_seconds = clock(self.m.device) - t
        rows, out = list(range(len(prompts))), [None] * len(prompts)

        def collect(which):
            ids, P, n = self.ids.tolist(), self.P.tolist(), self.length.tolist()
            loops, steps, by, layers, work = (x.tolist() for x in (self.loops, self.steps, self.by_loop, self.layers, self.work))
            for j in which:
                out[rows[j]] = {"tokens": ids[j][P[j]:P[j] + n[j]], "loops": loops[j], "steps": steps[j], "by_loop": by[j],
                                "layers": [self.prompt_layers, layers[j]], "work": [self.prompt_layers * P[j], work[j]]}
                if self.gold is not None:
                    span = slice(P[j], P[j] + n[j])
                    out[rows[j]].update(nll=self.nll[j, span].tolist(), at_loop=self.at_loop[j, span].tolist())

        while True:
            over = self.step()
            n = int(over.sum())
            if n == len(rows):
                collect(range(len(rows)))
                return out
            if n >= max(1, (1 - compact) * len(rows)):
                f = over.tolist()
                collect([j for j, x in enumerate(f) if x])
                keep = [j for j, x in enumerate(f) if not x]
                self.keep_rows(torch.tensor(keep, device=self.m.device))
                rows = [rows[j] for j in keep]
