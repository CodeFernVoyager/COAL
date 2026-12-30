"""Tiny random Basil and LDLM models, and a plain decoder for one prompt that keeps every token's KV in a dict and lists
for every token which columns it reads and how many loops it takes part in. Used as the reference for `coal/block.py`."""
import math

import torch
import torch.nn.functional as F

from coal.basil import NAMES, Basil
from coal.block import COMMIT, FIRST, PROMPT
from coal.ldlm import LDLM


def tiny_basil(seed=0, d=32, V=61, block=8, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    cfg = dict(dim=d, n_heads=4, vocab_size=V, block_size=block, noise_eps=1e-3, pad_token_id=1, loop_layers=[1, 2], n_layers=5,
               loop_train_max_loops=4, rotary_base=10000)
    shape = dict(ada_w=(6 * d, 16), ada_b=(6 * d,), qkv=(3 * d, d), o=(d, d), n1=(d,), n2=(d,), up_w=(4 * d, d), up_b=(4 * d,),
                 down_w=(d, 4 * d), down_b=(d,))
    sd = {f"layers.{i}.{n}": 1 + 0.1 * r(*shape[k]) if k in ("n1", "n2") else r(*shape[k]) * scale
          for i in range(5) for k, n in NAMES.items()}
    sd.update({"tok_embeddings.embedding": r(V, d), "output.weight": r(V, d), "sigma_map.mlp.0.weight": r(16, 256) * 0.1,
               "sigma_map.mlp.0.bias": r(16), "sigma_map.mlp.2.weight": r(16, 16), "sigma_map.mlp.2.bias": r(16),
               "norm.norm_final.weight": 1 + 0.1 * r(d), "norm.adaLN_modulation.weight": r(2 * d, 16) * 0.1,
               "norm.adaLN_modulation.bias": r(2 * d) * 0.1, "loophole_norm.weight": r(d) * 0.3, "loop_write.proj.weight": r(d, d) * 0.3,
               "loop_write.gate": r(d), "loop_write.log_rate": r(d)})
    return Basil({"backbone." + k: v for k, v in sd.items()}, cfg, "cpu", torch.float32)


def tiny_ldlm(seed=0, d=32, V=61, block=8, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    cfg = dict(causal=False, injection_type="diagonal", prelude_norm=True, tie_embeddings=True, n_embd=d, num_attention_heads=4,
               norm_eps=1e-6, block_size=512, vocab_size=V, n_layers_in_prelude=1, n_layers_in_recurrent_block=2, n_layers_in_coda=1)
    sd = {"transformer.wte.weight": r(V, d), "transformer.adapter.dt_bias": r(d), "transformer.adapter.A_log": r(d),
          "transformer.adapter.B": r(d, d) * scale, "transformer.C.weight": r(d, d) * scale,
          "transformer.ln_prelude.weight": 1 + 0.1 * r(d), "transformer.ln_f.weight": 1 + 0.1 * r(d)}
    for gi, name in enumerate(["prelude.0", "core_block.0", "core_block.1", "coda.0"]):
        p = f"transformer.{name}."
        sd.update({p + "norm_1.weight": 1 + 0.1 * r(d), p + "norm_2.weight": 1 + 0.1 * r(d), p + "mlp.fc.weight": r(4 * d, d) * scale,
                   p + "mlp.proj.weight": r(d, 4 * d) * scale, p + "attn.ve_gate.weight": r(4, 32), f"value_embeds.{gi}.weight": r(V, d) * scale})
        sd.update({p + f"attn.c_{z}.weight": r(d, d) * scale for z in ("q", "k", "v", "proj")})
    t = torch.arange(512).float()[:, None] / 10000 ** (torch.arange(0, 8, 2).float() / 8)
    sd["freqs_cis"] = torch.stack([t.cos(), t.sin()], -1)[None, :, None]
    m = LDLM(sd, cfg, "cpu", torch.float32)
    m.block = block
    return m


@torch.inference_mode()
def reference(m, prompt, item, p, c, noise, stop=()):
    """The policy, one prompt, one token at a time in the bookkeeping. Returns tokens, the pass that wrote each, and passes."""
    Bk, K, P, it = m.block, c.max_new // m.block, len(prompt), torch.tensor([item])
    store = {}                                                   # (stage, plane, layer, column) -> k, v
    level = lambda n: None if m.sigma(torch.zeros(1)) is None else float(m.sigma(torch.tensor([n]))[0])
    tok = list(prompt) + noise.blank(it, K, Bk)[0].tolist()

    def run(cells, more=0, goes_on=None):
        """cells: dicts with col, sigma, limit (first column not read), loops, coda, h, latent. They loop on, up to `more` loops,
        while goes_on(loop, how much each of them changed in the last one)."""
        def stage(name, plane, cs, x, step):
            cols = torch.tensor([z["col"] for z in cs])
            top = max(z["limit"] for z in cs)

            def kv(i, k, v):
                for j, z in enumerate(cs):
                    store[name, plane, i, z["col"]] = k[0, :, j], v[0, :, j]
                have = [store.get((name, plane, i, q), (torch.zeros_like(k[0, :, 0]),) * 2) for q in range(top)]
                return torch.stack([h[0] for h in have], 1)[None], torch.stack([h[1] for h in have], 1)[None]
            mask = torch.tensor([[q < z["limit"] for q in range(top)] for z in cs])[None, None]
            ids = torch.tensor([[tok[z["col"]] for z in cs]])
            sig = None if cs[0]["sigma"] is None else torch.tensor([[z["sigma"] for z in cs]])
            return step(x, m.context(ids, sig), m.rope(cols[None]), kv, mask)
        x = m.embed(torch.tensor([[tok[z["col"]] for z in cells]]))
        for j, z in enumerate(cells):
            if z.get("latent") is not None:
                x[:, j:j + 1] = m.add_latent(x[:, j:j + 1], z["latent"][None, None])
        e = stage("prelude", 0, cells, x, m.prelude)
        for j, z in enumerate(cells):
            z["e"] = e[0, j]
        for r in range(max(max(z["loops"] for z in cells), more)):
            cs = [z for z in cells if z["loops"] > r]
            if not cs:
                if not goes_on(r, [float((z["h"] - z["was"]).norm() / z["h"].norm()) for z in cells]):
                    break
                cs = cells
            h = stage("core", min(r, p.n_planes - 1), cs, torch.stack([z["h"] for z in cs])[None],
                      lambda x, *a: m.loop(x, torch.stack([z["e"] for z in cs])[None], *a))
            for j, z in enumerate(cs):
                z["was"], z["h"] = z["h"], h[0, j]
        cs = [z for z in cells if z["coda"]]
        y = stage("coda", 0, cs, torch.stack([z["h"] for z in cs])[None], m.coda)
        for j, z in enumerate(cs):
            z["y"] = y[0, j]

    def block(k, where, sigma, limit, loops, coda=True, state=None):
        s = noise.state(it, k, where, Bk)[0] if state is None else state
        return [dict(col=P + k * Bk + j, sigma=sigma, limit=limit, loops=loops, coda=coda, h=s[j]) for j in range(Bk)]
    s = noise.state(it, -1, PROMPT, P)[0]
    cells = [dict(col=j, sigma=level(0) and 0.0, limit=(j // Bk + 1) * Bk if m.prompt_is_block_causal else P, loops=p.write, coda=True, h=s[j])
             for j in range(P)]
    ride = block(0, FIRST, level(0), P + Bk, p.write, False) if p.prewarm else []
    run(cells + ride)
    warm = torch.stack([z["h"] for z in ride]) if ride else None
    clean = None if level(0) is None else 0.0
    when, passes, last, settled = [0] * len(tok), 0, None, p.c             # settled: loops the last block did in this one
    for k in range(K):
        a, open_, t, latent, nxt, news = P + k * Bk, [True] * Bk, 0, None, None, math.inf
        while any(open_):
            cold = p.start == "cold" if t else warm is None
            loops = (p.first or p.S) if cold and (t == 0 or p.start == "warm") else p.S
            if not cold:
                z = noise.state(it, k, FIRST + t, Bk)[0]
                fresh = lambda j: p.reset and t and not open_[j] and when[a + j] == t - 1
                warm = torch.stack([z[j] if fresh(j) else warm[j] for j in range(Bk)])
            again = []
            if p.commit == "joint" and settled < p.c:
                again = settle(p, when, a - Bk, Bk, last, clean, a, min(loops, p.c) if t == 0 else loops)
            now = block(k, FIRST + t, level(Bk - sum(open_)), a + Bk, loops, state=None if cold else warm)
            for j, z in enumerate(now):
                z["latent"] = None if latent is None or not m.has_latent else latent[j]
            whole, h_old, y_old = now, warm, latent
            if p.freeze and t:
                now = [z for j, z in enumerate(now) if open_[j] or when[a + j] >= t - p.freeze]
            ahead = []
            if sum(open_) <= p.prewarm and k + 1 < K:
                ahead = block(k + 1, FIRST, level(0), a + 2 * Bk, loops, False, nxt)
            is_open = list(open_)
            unsettled = lambda r, d: (p.nats and news > p.nats * p.grow ** (r - loops)) or (p.eps and sum(x for x, o in zip(d, is_open) if o) > p.eps * sum(is_open))
            run(again + now + ahead, 0 if again or ahead else p.more, unsettled)
            for z in again:
                last[z["col"] - a + Bk] = z["h"]
            settled += again[0]["loops"] if again else 0
            for j, z in enumerate(whole):
                if "y" not in z:                                 # frozen: it keeps its old state
                    z["h"], z["y"] = h_old[j], y_old[j]
            now = whole
            warm = torch.stack([z["h"] for z in now])
            nxt = torch.stack([z["h"] for z in ahead]) if ahead else nxt
            latent = torch.stack([z["y"] for z in now])
            sig = None if level(0) is None else torch.tensor([[z["sigma"] for z in now]])
            ids = torch.tensor([[tok[z["col"]] for z in now]])
            lp = m.logits(m.features(torch.stack([z["y"] for z in now])[None], m.context(ids, sig)))[0].log_softmax(-1)
            conf, arg = lp.max(-1)
            ent = -(lp.exp() * lp).sum(-1)
            order, news = sorted([j for j in range(Bk) if open_[j]], key=lambda j: (-float(conf[j]), j))[:c.k], 0.0
            for i, j in enumerate(order):
                if c.mode == "top" or i == 0 or float(ent[j]) <= c.tau:
                    tok[a + j], when[a + j], open_[j], news = int(arg[j]), t, False, news - float(conf[j])
            t, passes = t + 1, passes + 1
        if any(x in tok[a:a + Bk] for x in stop) or k + 1 == K:
            return tok[P:a + Bk], when[P:a + Bk], passes
        last, warm, settled = warm.clone(), nxt, 0
        if p.reset:
            z = noise.state(it, k, COMMIT, Bk)[0]
            last = torch.stack([z[j] if when[a + j] == max(when[a:a + Bk]) else last[j] for j in range(Bk)])
        if p.commit == "cold":
            run(block(k, COMMIT, clean, a + Bk, p.write))


def settle(p, when, a, Bk, state, clean, limit, loops):
    cols = range(Bk)
    if p.settle > 0:
        cols = sorted(sorted(cols, key=lambda j: (when[a + j], j))[-p.settle:])
    return [dict(col=a + j, sigma=clean, limit=limit, loops=loops, coda=True, h=state[j]) for j in cols]
