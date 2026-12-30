"""Block-causal denoising with a KV cache for looped models that run prelude -> core x S -> coda (Basil, LDLM).

A block of 32 positions is denoised in several passes; a pass is one forward of the block and writes at least one token.
Finished blocks are read from the cache. One engine runs every policy, so methods differ only in the `Policy`.

Rows of a batch share block boundaries (prompts are left-padded) but not the number of passes: a row whose block is
finished sits out until the others are done, so its output does not depend on the batch it is in.
"""
from dataclasses import dataclass

import torch

from coal.io import clock

PROMPT, COMMIT, FIRST = 0, 1, 2            # where a random draw belongs to; pass t > 0 of a block uses FIRST + t
PHASES = ("prompt", "denoise", "commit")


@dataclass(frozen=True)
class Policy:
    planes: str = "matched"    # copies of the core layers' KV: "matched" one per loop, "first" loop 1 + a shared one,
                               # "single" one, always of the last loop
    S: int = 4                 # loops of a denoising pass
    start: str = "cold"        # loop state at a new pass: "cold" noise, "warm" the block's state after the last pass
    first: int = 0             # loops of a block's first pass if its state starts from noise (0: S)
    write: int = 4             # loops over the prompt, and of a "cold" commit
    commit: str = "cold"       # how a finished block gets into the cache:
                               #   "cold"  a separate pass from noise with `write` loops, as in the released decoders
                               #   "joint" no pass of its own: the block goes along in the next block's passes, until it has
                               #           done `c` loops there
                               #   "none"  the KV of each row's last denoising pass stay
    c: int = 1                 # loops of a joint commit
    settle: int = 0            # a joint commit encodes only the last `settle` written tokens again; the others keep the KV of
                               # the last pass they were in (0: the whole block)
    freeze: int = 0            # a written token takes part in this many more passes of its block, then its KV stay as they
                               # are (0: in all)
    reset: int = 0             # warm, 1: a token that was just written starts from noise again, unwritten positions go on
    more: int = 0              # some rows loop on after the pass's own loops, up to this many in all (0: none). A pass that other
                               # blocks join has no such rows. A row goes on, asked again after every loop, if
    nats: float = 0.0          #   its last pass wrote more surprise than this, the sum of -log p of its tokens (0: not asked),
    grow: float = 1.0          #   where every further loop takes this many times more; or if
    eps: float = 0.0           #   its open positions still changed more than this in the last loop, relative to their size (0: not asked)
    prewarm: int = 0           # the next block joins the passes of a block with at most this many open positions
    cache: int = 1             # 0: no cache, every pass computes the prompt and the finished blocks again (speed baseline)
    k_loop: int = 0            # analysis only: every loop of a denoising pass reads the finished blocks' K of this loop, not
    v_loop: int = 0            # of its own (0: as `planes` says); the same for V. Needs one copy per loop

    @staticmethod
    def parse(text):
        """"single,start=warm,S=1,first=4,commit=joint" """
        planes, *rest = text.split(",")
        kw = dict(x.split("=") for x in rest)
        cast = {"start": str, "commit": str, "nats": float, "grow": float, "eps": float}
        p = Policy(planes, **{k: cast.get(k, int)(v) for k, v in kw.items()})
        assert not (p.more and p.freeze), "frozen tokens have no state to loop on with"
        return p

    @property
    def n_planes(self):
        """"matched": as many copies as loops that both a writer and a reader reach."""
        reach = self.write if self.k_loop or self.v_loop else max(self.S, self.first, self.more)
        n = {"matched": min(self.write, reach), "first": min(self.write, 2), "single": 1}[self.planes]
        assert max(self.k_loop, self.v_loop) <= n
        assert n == 1 or self.commit == "cold" or (self.commit == "none" and n <= self.S), "this commit cannot fill one copy per loop"
        return n


@dataclass(frozen=True)
class Decode:
    mode: str = "top"          # "top": write the k most confident positions of every pass
    k: int = 1                 # "entropy": the most confident one, plus those of the k most confident with entropy <= tau
    tau: float = 0.3
    max_new: int = 1024

    @staticmethod
    def parse(text, max_new):
        mode, *rest = text.split(",")
        kw = {k: float(v) if k == "tau" else int(v) for k, v in (x.split("=") for x in rest)}
        return Decode(mode, max_new=max_new, **kw)


def pick(x, off):
    """x: (rows, positions, d); off: (rows, width) positions"""
    return x.gather(1, off[..., None].expand(-1, -1, x.shape[-1]))


class Noise:
    """Start states and the content of unwritten positions. A draw depends only on (seed, item, block, where), so a result
    does not change with the batch, and every policy sees the same draws at the same place."""

    def __init__(self, m, seed, size=1 << 15):
        g = torch.Generator().manual_seed(1_000_003 * (seed + 1))
        self.size = size
        self.states = m.start_state((size, m.d), g).to(m.device, m.embed(torch.zeros(1, 1, dtype=torch.long, device=m.device)).dtype)
        self.tokens = m.blank((size,), g).to(m.device)

    def _at(self, items, block, where, width, shift=0):
        start = items * 7919 + (block + 1) * 104729 + where * 1299709 - shift
        return (start[:, None] + torch.arange(width, device=items.device)) % self.size

    def state(self, items, block, where, width, shift=0):
        return self.states[self._at(items, block, where, width, shift)]

    def blank(self, items, n_blocks, width):
        return torch.cat([self.tokens[self._at(items, k, PROMPT, width)] for k in range(n_blocks)], 1)


class Store:
    """KV of all layers: (B, H, columns, head_dim); the core layers have `planes` copies. Columns are added when an answer
    needs them, up to `most`."""
    STEP = 512

    def __init__(self, m, B, start, most, planes):
        self.L, self.most = min(start + self.STEP, most), most
        make = lambda n: [[torch.zeros(B, m.H, self.L, m.hd, dtype=m.dtype, device=m.device) for _ in range(2)] for _ in range(n)]
        self.data = {s: [make(n) for _ in range(planes if s == "core" else 1)] for s, n in m.n_layers.items()}
        self.allocated = B * self.L * self.bytes_per_token()

    def reserve(self, L):
        if min(L, self.most) > self.L:
            more = min(max(L, self.L + self.STEP), self.most) - self.L
            for pair in self.pairs():
                for j in range(2):
                    B, H, _, d = pair[j].shape
                    pair[j] = torch.cat([pair[j], pair[j].new_zeros(B, H, more, d)], 2)
            self.L += more
            self.allocated = max(self.allocated, B * self.L * self.bytes_per_token())

    def pairs(self):
        return [pair for stage in self.data.values() for plane in stage for pair in plane]

    @property
    def copies(self):
        return len(self.pairs())

    def bytes_per_token(self):
        return sum(x.shape[1] * x.shape[3] * x.element_size() for pair in self.pairs() for x in pair)

    def keep_rows(self, idx):
        for pair in self.pairs():
            for j in range(2):
                pair[j] = pair[j][idx]


@dataclass
class Part:
    """Tokens of a pass that are treated alike. A pass is a list of parts, left to right."""
    cols: object               # (a, b): the columns a .. b-1 of every row; or a tensor (rows, width) of columns
    limit: object              # the first column these tokens may not read; for a prompt a list with one entry per token
    h: torch.Tensor            # the loop state they enter with; afterwards the state they leave with
    loops: int                 # loops they take part in
    coda: bool = True
    written: torch.Tensor = None      # how many tokens of their block are written (sets the noise level); None: all are final
    latent: torch.Tensor = None       # added to the embeddings
    valid: torch.Tensor = None        # scattered columns only: False marks filler positions, whose outputs are ignored

    @property
    def width(self):
        return self.h.shape[1]


class Window:
    """Where some parts of a pass write their KV and what they may read."""

    def __init__(self, eng, rows, parts):
        dev = eng.m.device
        pad = eng.pad if rows is None else eng.pad[rows]
        n = len(pad)
        limits = [x for p in parts for x in (p.limit if isinstance(p.limit, list) else [p.limit] * p.width)]
        # the parts at the end that are consecutive columns are written as one slice, the others one by one
        self.rows, self.e, cut = rows, max(limits), len(parts)
        self.a = self.b = self.e
        while cut and isinstance(parts[cut - 1].cols, tuple) and (cut == len(parts) or parts[cut - 1].cols[1] == self.a):
            self.a, self.b = parts[cut - 1].cols[0], self.b if cut < len(parts) else parts[cut - 1].cols[1]
            cut -= 1
        self.cols = torch.cat([eng.columns(p.cols, n) for p in parts], 1)
        self.n = sum(p.width for p in parts[:cut])
        if self.n:
            valid = [torch.ones(n, p.width, dtype=torch.bool, device=dev) if p.valid is None else p.valid for p in parts[:cut]]
            self.r, self.j = torch.cat(valid, 1).nonzero(as_tuple=True)
            self.c, self.r_store = self.cols[self.r, self.j], self.r if rows is None else rows[self.r]
        self.rope = eng.m.rope((self.cols - pad[:, None]).clamp_min(0))
        self.mask = None
        if eng.padded or min(limits) < self.e:
            key = torch.arange(self.e, device=dev)
            ok = (key[None] < torch.tensor(limits, device=dev)[:, None])[None]
            if eng.padded:                                        # padding is never read, except by itself
                ok = ok & (key[None] >= pad[:, None])[:, None] | (self.cols[..., None] == key)
            self.mask = ok[:, None]

    def bind(self, keys, values=None):
        """Attention callback: write this window's KV, then read everything left of e. `values`: take V from this copy
        and only K from the first one."""
        values = values or keys

        def put(X, x):
            if self.n:
                X[self.r_store, :, self.c] = x[self.r, :, self.j]
                x = x[:, :, self.n:]
            if self.rows is None:
                X[:, :, self.a:self.b] = x
                return X[:, :, :self.e]
            X[self.rows, :, self.a:self.b] = x
            return X[self.rows, :, :self.e]
        return lambda i, k, v: (put(keys[i][0], k), put(values[i][1], v))


class BlockEngine:
    def __init__(self, model, policy, decode, seed=0, noise=None):
        self.m, self.p, self.c, self.Bk = model, policy, decode, model.block
        self.noise = noise or Noise(model, seed)

    def columns(self, cols, n):
        return torch.arange(*cols, device=self.m.device).expand(n, -1) if isinstance(cols, tuple) else cols

    # ---- one pass ----------------------------------------------------------------------------------------
    def _forward(self, rows, parts, phase):
        """Runs the parts through prelude, loops and coda for some rows (None: all). Leaves every part's loop state in `h`,
        and its last hidden state and conditioning in `y` and `ctx` if it has a coda."""
        m, kv, planes = self.m, self.kv.data, len(self.kv.data["core"])
        R = slice(None) if rows is None else rows
        split = lambda x, ps: x.split([p.width for p in ps], 1)
        w = Window(self, rows, parts)
        ids = self.ids[R].gather(1, w.cols)
        x = m.embed(ids)
        if any(p.latent is not None for p in parts):
            x = torch.cat([z if p.latent is None else m.add_latent(z, p.latent) for z, p in zip(split(x, parts), parts)], 1)
        ctx = m.context(ids, self._levels(parts, len(ids)))
        e = m.prelude(x, ctx, w.rope, w.bind(kv["prelude"][0]), w.mask)
        self._count(R, phase, "prelude", parts)
        ctxs = split(m.spread(ctx, e.shape[1]), parts) if len(parts) > 1 else [ctx]
        for p, a, b in zip(parts, split(e, parts), ctxs):
            p.e, p.ctx = a, b
        now = None
        for r in range(max(p.loops for p in parts)):
            if now is None or any(p.loops == r for p in now):       # drop the parts that have run all their loops
                if now:
                    for p, z in zip(now, split(h, now)):
                        p.h = z
                now = [p for p in parts if p.loops > r]
                w = w if len(now) == len(parts) else Window(self, rows, now)
                h, e, ctx = (torch.cat([getattr(p, k) for p in now], 1) for k in ("h", "e", "ctx"))
            at = [min(r, planes - 1)] * 2
            if phase == "denoise":
                at = [x - 1 if x else y for x, y in zip((self.p.k_loop, self.p.v_loop), at)]
            before, h = h, m.loop(h, e, ctx, w.rope, w.bind(*(kv["core"][x] for x in at)), w.mask)
            self._count(R, phase, "core", now)
        for p, z in zip(now, split(h, now)):
            p.h = z
        if phase == "denoise" and len(parts) == 1 and parts[0].loops < self.p.more:
            self._loop_on(R, parts[0], before)
        last = [p for p in parts if p.coda]
        w = w if last == now else Window(self, rows, last)
        y = m.coda(torch.cat([p.h for p in last], 1), torch.cat([p.ctx for p in last], 1), w.rope, w.bind(kv["coda"][0]), w.mask)
        self._count(R, phase, "coda", last)
        for p, z in zip(last, split(y, last)):
            p.y = z

    def _loop_on(self, R, part, before):
        """More loops for the rows that need them; `before`: the state before the last loop."""
        p, core, every = self.p, self.kv.data["core"], torch.arange(len(self.items), device=self.m.device)[R]
        on, h, w = torch.arange(len(every), device=every.device), part.h.clone(), None
        for r in range(part.loops, p.more):
            need = torch.zeros(len(on), dtype=torch.bool, device=on.device)
            if p.nats:
                need |= self.news[every[on]] > p.nats * p.grow ** (r - part.loops)
            if p.eps:
                change, open_ = ((h[on] - before[on]).norm(dim=-1) / h[on].norm(dim=-1)).float(), self.open[every[on]]
                need |= (change * open_).sum(1) > p.eps * open_.sum(1)
            if not need.all():
                on, w = on[need], None
            if not len(on):
                break
            w = w or Window(self, every[on], [part])
            before = h.clone() if p.eps else None
            h[on] = self.m.loop(h[on], part.e[on], part.ctx[on], w.rope, w.bind(core[min(r, len(core) - 1)]), w.mask)
            self._count(every[on], "denoise", "core", [part])
        part.h = h

    def _levels(self, parts, n):
        """Noise level of every token of a pass, 0 for final ones; one column if it has a single part; None if the model
        takes none."""
        if self.m.sigma(self.n) is None:
            return None
        level = [torch.zeros(n, 1, device=self.m.device) if p.written is None else self.m.sigma(p.written)[:, None] for p in parts]
        return level[0] if len(parts) == 1 else torch.cat([x.expand(-1, p.width) for x, p in zip(level, parts)], 1)

    def _count(self, R, phase, stage, parts):
        i, layers = PHASES.index(phase), self.m.n_layers[stage]
        self.layers[R, i] += layers
        for p in parts:
            self.work[R, i] += layers * (p.width if p.valid is None else p.valid.sum(1))

    # ---- prompt ----------------------------------------------------------------------------------------
    @torch.inference_mode()
    def prefill(self, prompts, items, gold=None, when=None):
        """Allocates the cache and encodes the prompts. With prewarming, the first block rides along. gold, when: the true
        answer tokens and the pass that writes each of them (whole blocks), for teacher forcing."""
        m, p, Bk, dev = self.m, self.p, self.Bk, self.m.device
        B, self.P = len(prompts), max(map(len, prompts))
        self.K = self.c.max_new // Bk
        L = self.P + self.K * Bk
        self.items = torch.tensor(items, device=dev)
        self.pad = torch.tensor([self.P - len(t) for t in prompts], device=dev)
        self.padded = min(map(len, prompts)) < self.P
        ids = torch.full((B, self.P), m.pad_id)
        for b, t in enumerate(prompts):
            ids[b, self.P - len(t):] = torch.tensor(t)
        self.ids = torch.cat([ids.to(dev), self.noise.blank(self.items, self.K, Bk)], 1)
        self.when = torch.zeros(B, L, dtype=torch.long, device=dev)
        self.gold = None
        if gold is not None:
            self.gold, self.plan = torch.zeros(B, L, dtype=torch.long), torch.zeros(B, L, dtype=torch.long)
            for b, (g, w) in enumerate(zip(gold, when)):
                self.gold[b, self.P:self.P + len(g)], self.plan[b, self.P:self.P + len(g)] = torch.tensor(g), torch.tensor(w)
            self.gold, self.plan = self.gold.to(dev), self.plan.to(dev)
            self.nll = torch.zeros(B, L, device=dev)
        self.kv = Store(m, B, self.P, L, p.n_planes)
        self.passes = torch.zeros(B, dtype=torch.long, device=dev)
        self.layers, self.work = (torch.zeros(B, 3, dtype=torch.long, device=dev) for _ in range(2))
        self.n = self.passes.clone()
        self.open = torch.zeros(B, Bk, dtype=torch.bool, device=dev)
        self.h, self.h_prev, self.h_next, self.y = (None,) * 4         # loop states, and the last hidden state
        self.ready, self.ready_next = (torch.zeros(B, dtype=torch.bool, device=dev) for _ in range(2))
        self.settled = torch.full((B,), p.c, device=dev)               # loops of its joint commit the last block has done
        self.news = torch.zeros(B, device=dev)                         # surprise of what the last pass has written
        parts = [self._prompt(slice(None))]
        if p.prewarm:
            parts.append(self._block(0, slice(None), self.noise.state(self.items, 0, FIRST, Bk), p.write, coda=False))
        self._forward(None, parts, "prompt")
        if p.prewarm:
            self.h, self.ready = parts[1].h.clone(), ~self.ready

    def _prompt(self, R):
        P = self.P
        limit = [(j // self.Bk + 1) * self.Bk for j in range(P)] if self.m.prompt_is_block_causal else P
        return Part((0, P), limit, self.noise.state(self.items[R], -1, PROMPT, P, self.pad[R]), self.p.write)

    def _block(self, k, R, h, loops, **kw):
        """Block k as a part, unwritten unless told otherwise."""
        a = self.P + k * self.Bk
        return Part((a, a + self.Bk), a + self.Bk, h, loops, **{"written": self.n[R] * 0, **kw})

    # ---- one block -------------------------------------------------------------------------------------
    @torch.inference_mode()
    def run_block(self, k):
        p = self.p
        self.kv.reserve(self.P + (k + 2) * self.Bk)                      # this block and the next one
        self.open[:], self.n[:], self.news[:] = True, 0, float("inf")
        t = 0
        while True:
            # rows that need the same parts and the same number of loops run together
            left = self.open.sum(1)
            ahead = (left <= p.prewarm) & (k + 1 < self.K)
            cold = torch.full_like(ahead, p.start == "cold") if t else ~self.ready
            settling = (self.settled < p.c) & (p.commit == "joint")
            key = torch.where(left > 0, 4 * settling + 2 * ahead + cold, -1).tolist()
            groups = {}
            for b, x in enumerate(key):
                if x >= 0:
                    groups.setdefault(x, []).append(b)
            if not groups:
                break
            for x, rows in groups.items():
                self._pass(k, t, None if len(rows) == len(key) else torch.tensor(rows, device=self.m.device), *(bool(x & y) for y in (4, 2, 1)))
            t += 1
        self.h_prev, self.h, self.h_next = self.h, self.h_next, None
        self.settled = self.settled * 0
        self.ready, self.ready_next = self.ready_next, self.ready & False

    def _pass(self, k, t, rows, settling, ahead, cold):
        """Pass t over block k for some rows (None: all), together with block k - 1 if `settling` and k + 1 if `ahead`."""
        m, p, Bk = self.m, self.p, self.Bk
        R = slice(None) if rows is None else rows
        items, a = self.items[R], self.P + k * Bk
        loops = (p.first or p.S) if cold and (t == 0 or p.start == "warm") else p.S
        new = (~self.open[R] & (self.when[R, a:a + Bk] == t - 1))[..., None]      # the tokens the last pass has written
        h = self.noise.state(items, k, FIRST + t, Bk) if cold or p.reset else None
        if not cold:
            h = torch.where(new, h, self.h[R]) if p.reset else self.h[R]
        now = self._block(k, R, h, loops, written=self.n[R])
        if m.has_latent and t:
            now.latent = self.y[R]
        off = None
        if p.freeze and t:                                          # leave out what was written more than `freeze` passes ago
            off, now.valid = self._first(self.open[R] | (self.when[R, a:a + Bk] >= t - p.freeze))
            now.cols, now.h = a + off, pick(now.h, off)
            now.latent = None if now.latent is None else pick(now.latent, off)
        parts = [now]
        if settling:
            old, old_off = self._settling(k - 1, R, a, min(loops, p.c) if t == 0 else loops)
            parts = [old, now]
        if not p.cache:                                             # everything again, as if there were no cache
            done = [self._block(j, R, self.noise.state(items, j, COMMIT, Bk), loops, written=None) for j in range(k)]
            parts = [self._prompt(R), *done, now]
            parts[0].loops = loops
        if ahead:
            h = self.noise.state(items, k + 1, FIRST, Bk)
            h = h if self.h_next is None else torch.where(self.ready_next[R][:, None, None], self.h_next[R], h)
            parts.append(self._block(k + 1, R, h, loops, coda=False))
        self._forward(rows, parts, "denoise")
        if ahead:
            self._set("h_next", rows, parts[-1].h)
            self.ready_next[R] = True
        if settling:
            self._put("h_prev", R, old_off, None, old.h)
            self.settled[R] += old.loops
        self._put("h", R, off, now.valid, now.h)
        self._put("y", R, off, now.valid, now.y)
        self.passes[R] += 1
        self._write(k, t, R, m.features(self.y[R], now.ctx[:, :1]))

    def _put(self, name, R, off, valid, x):
        """Results of the positions `off` of a block (None: all) back to their places; the others keep what they had."""
        if off is not None:
            old, off = getattr(self, name)[R], off[..., None].expand_as(x)
            x = old.scatter(1, off, x if valid is None else torch.where(valid[..., None], x, old.gather(1, off)))
        self._set(name, None if isinstance(R, slice) else R, x)

    def _set(self, name, rows, x):
        if rows is None:
            setattr(self, name, x)
            return
        if getattr(self, name) is None:
            setattr(self, name, torch.zeros(len(self.items), *x.shape[1:], dtype=x.dtype, device=x.device))
        getattr(self, name)[rows] = x

    @staticmethod
    def _first(chosen):
        """Offsets of the chosen positions of every row, in order, and which of them are chosen: rows with fewer chosen
        positions than others are filled up with the ones that were not."""
        width = int(chosen.sum(1).max())
        off = (~chosen).long().argsort(dim=1, stable=True)[:, :width].sort(1).values
        return off, chosen.gather(1, off)

    def _settling(self, k, R, limit, loops):
        """The tokens of block k that a joint commit encodes, as a part, and their offsets in the block (None: all)."""
        p, a, h = self.p, self.P + k * self.Bk, self.h_prev[R]
        when = self.when[R, a:a + self.Bk]
        if p.reset:                                                 # the ones of the last pass, unless they went on already
            new = (when == when.max(1, keepdim=True).values) & (self.settled[R] == 0)[:, None]
            h = torch.where(new[..., None], self.noise.state(self.items[R], k, COMMIT, self.Bk), h)
        if not p.settle:
            return Part((a, a + self.Bk), limit, h, loops), None
        rank = when * self.Bk + torch.arange(self.Bk, device=h.device)
        off = rank.topk(p.settle, 1).indices.sort(1).values
        return Part(a + off, limit, pick(h, off), loops), off

    def _write(self, k, t, R, feat):
        """Choose the positions this pass writes, and their tokens."""
        c, dev = self.c, self.m.device
        a = self.P + k * self.Bk
        b, open_ = a + self.Bk, self.open[R]
        r, j = open_.nonzero(as_tuple=True)
        lp = self.m.logits(feat[r, j]).log_softmax(-1)
        best, arg = lp.max(-1)
        put = lambda fill, x: torch.full(open_.shape, fill, device=dev, dtype=x.dtype).index_put_((r, j), x)
        if self.gold is None:
            token, loss = put(0, arg), put(0.0, -best)
            rank = put(float("-inf"), best).argsort(dim=1, descending=True, stable=True).argsort(dim=1)
            write = (rank < c.k) & open_
            if c.mode == "entropy":
                write &= (rank == 0) | (put(float("inf"), -(lp.exp() * lp).sum(-1)) <= c.tau)
        else:
            token, write = self.gold[R][:, a:b], open_ & (self.plan[R][:, a:b] == t)
            loss = put(0.0, -lp.gather(1, token[r, j][:, None])[:, 0])
            self.nll[R, a:b] = torch.where(write, loss, self.nll[R, a:b])
        self.ids[R, a:b] = torch.where(write, token, self.ids[R, a:b])
        self.when[R, a:b] = torch.where(write, t, self.when[R, a:b])
        self.open[R] = open_ & ~write
        self.n[R] += write.sum(1)
        self.news[R] = (loss * write).sum(1).float()

    # ---- between two blocks ----------------------------------------------------------------------------
    @torch.inference_mode()
    def commit(self, k):
        """The separate pass that brings block k into the cache, for the policies that have one."""
        if self.p.commit == "cold" and self.p.cache:
            h = self.noise.state(self.items, k, COMMIT, self.Bk)
            self._forward(None, [self._block(k, slice(None), h, self.p.write, written=None)], "commit")

    def keep_rows(self, idx):
        names = ["items", "pad", "ids", "when", "passes", "layers", "work", "n", "open", "ready", "ready_next", "h", "h_prev",
                 "h_next", "y", "settled", "news"] + (["gold", "plan", "nll"] if self.gold is not None else [])
        for x in names:
            if getattr(self, x) is not None:
                setattr(self, x, getattr(self, x)[idx])
        self.kv.keep_rows(idx)

    def extra(self, j):
        """More to report about row j when its answer is finished."""
        return {}

    # ---- whole answers -----------------------------------------------------------------------------------
    @torch.inference_mode()
    def generate(self, prompts, items, stop=(), gold=None, when=None):
        """One dict per prompt: tokens (whole blocks), length (up to and without the stop token), the pass that wrote each
        token, passes, sequential layers and layer evaluations by phase. With `gold` also the loss of every token when it
        is written. stop: token ids, or a function that finds the length of a finished answer (None: not finished)."""
        end = stop if callable(stop) else lambda x: min((x.index(s) for s in stop if s in x), default=None)
        t = clock(self.m.device)
        self.prefill(prompts, items, gold, when)
        self.prompt_seconds = clock(self.m.device) - t
        rows, out = list(range(len(prompts))), [None] * len(prompts)
        blocks = [self.K] * len(prompts) if gold is None else [len(g) // self.Bk for g in gold]
        for k in range(self.K):
            self.run_block(k)
            text = self.ids[:, self.P:self.P + (k + 1) * self.Bk].tolist()
            ends = [end(x) for x in text]
            over = [j for j, i in enumerate(rows) if k + 1 == blocks[i] or (gold is None and ends[j] is not None)]
            for j in over:
                span = slice(self.P, self.P + len(text[j]))
                length = len(text[j]) if ends[j] is None else ends[j]
                out[rows[j]] = {"tokens": text[j], "length": length, "when": self.when[j, span].tolist(),
                                "passes": int(self.passes[j]), "layers": self.layers[j].tolist(), "work": self.work[j].tolist(), **self.extra(j)}
                if gold is not None:
                    out[rows[j]]["nll"] = self.nll[j, span].tolist()
            keep = sorted(set(range(len(rows))) - set(over))
            if not keep:
                return out
            if over:
                self.keep_rows(torch.tensor(keep, device=self.m.device))
                rows = [rows[j] for j in keep]
            self.commit(k)


class Remembering(BlockEngine):
    """Keeps its predictions for the current block: seen[pass] is (rows, positions, vocabulary), filled where a position is open."""

    def run_block(self, k):
        self.seen = {}
        super().run_block(k)

    def _write(self, k, t, R, feat):
        r, j = self.open[R].nonzero(as_tuple=True)
        lp = self.m.logits(feat[r, j]).log_softmax(-1).half()
        if t not in self.seen:
            self.seen[t] = lp.new_zeros(len(self.items), self.Bk, lp.shape[-1])
        self.seen[t][r if isinstance(R, slice) else R[r], j] = lp
        super()._write(k, t, R, feat)


class Compared(BlockEngine):
    """Runs another policy along on the same fixed answers and compares the predictions at every open position of every pass:
    `kl` is the mean divergence from the other policy, `same` how often the most likely token agrees."""

    def __init__(self, model, policy, other, decode, noise):
        super().__init__(model, policy, decode, noise=noise)
        self.other = Remembering(model, other, decode, noise=noise)

    def prefill(self, prompts, items, gold=None, when=None):
        assert gold is not None, "only fixed answers keep the two policies in step"
        self.other.prefill(prompts, items, gold, when)
        super().prefill(prompts, items, gold, when)
        self.gap = torch.zeros(len(prompts), 3, device=self.m.device)

    def run_block(self, k):
        self.other.run_block(k)
        super().run_block(k)

    def commit(self, k):
        self.other.commit(k)
        super().commit(k)

    def keep_rows(self, idx):
        self.other.keep_rows(idx)
        super().keep_rows(idx)
        self.gap = self.gap[idx]

    def _write(self, k, t, R, feat):
        r, j = self.open[R].nonzero(as_tuple=True)
        rows = torch.arange(len(self.items), device=self.m.device)[R][r]
        p, q = self.other.seen[t][rows, j].float(), self.m.logits(feat[r, j]).log_softmax(-1)
        kl, same = (p.exp() * (p - q)).sum(-1), p.argmax(-1) == q.argmax(-1)
        self.gap.index_add_(0, rows, torch.stack([kl, same.float(), torch.ones_like(kl)], 1))
        super()._write(k, t, R, feat)

    def extra(self, j):
        kl, same, n = self.gap[j].tolist()
        return {"kl": kl / n, "same": same / n}
