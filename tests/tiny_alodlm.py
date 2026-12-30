"""A tiny random ALoDLM and a plain, unbatched decoder written straight from the published algorithm.
The decoder keeps every KV in a dict keyed by (layer, loop); it is the reference for `coal/window.py`."""
import torch
import torch.nn.functional as F

from coal.alodlm import NAMES, ALoDLM


def tiny(layers=5, start=1, end=4, d=32, vocab=61, seed=0, scale=0.35, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    cfg = dict(hidden_size=d, num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6,
               num_hidden_layers=layers, rope_theta=1e4)
    loop = dict(max_depth=4, mask_token_id=vocab - 1, loop_start=start, loop_end=end)
    r = lambda *s: torch.randn(*s, generator=g)
    shape = dict(n1=(d,), n2=(d,), q=(32, d), k=(16, d), v=(16, d), o=(d, 32), qn=(8,), kn=(8,), gate=(48, d), up=(48, d), down=(d, 48))
    sd = {"model.embed_tokens.weight": r(vocab, d), "lm_head.weight": r(vocab, d) * 0.6, "model.norm.weight": 1 + 0.1 * r(d)}
    for i in range(layers):
        for k, name in NAMES.items():
            s = shape[k]
            sd[f"model.layers.{i}.{name}.weight"] = 1 + 0.1 * r(*s) if len(s) == 1 else r(*s) * scale
    gate = {"net.weight": r(1, d) * 0.1, "net.bias": torch.tensor([-1.0]), "depth_bias": torch.tensor([0.0, 0.3, 0.6, 0.0])}
    return ALoDLM(sd, gate, cfg, loop, "cpu", dtype)


@torch.inference_mode()
def reference(m, prompt, c, planes="matched", prefill=4, depth=4, eos=(), upto=4):
    """The released decoding rule for one prompt. planes: "matched" | "single" | "first" """
    core, D, pen, prefill = m.stages["core"], depth, c.tau * 0.05, min(prefill, upto)
    slot = {"matched": lambda r: r, "single": lambda r: 0, "first": lambda r: min(r, 1)}[planes]
    cache, n_cached = {}, 0

    def run(i, x, pos, r, win):
        key = (i, slot(r) if i in core else 0)
        T = x.shape[1]
        old = cache.get(key)
        n = 0 if old is None else old[0].shape[2]
        mask = torch.cat([torch.ones(T, n, dtype=torch.bool), torch.ones(T, T, dtype=torch.bool).tril()], 1)[None, None].repeat(1, 1, m.group, 1)

        def kv(k, v):
            win[i, r] = k, v
            return (k, v) if old is None else (torch.cat([old[0], k], 2), torch.cat([old[1], v], 2))
        return m.layer(i, x, m.rope(pos[None]), kv, mask)

    def append(win, count, ran):
        if not count:
            return
        ran = min(ran, upto)                                 # later loops never reach the cache
        for i in range(len(m.layers)):
            if i in core:
                for s in sorted({slot(r) for r in range(max(D, prefill))}):
                    rs = [r for r in range(ran) if slot(r) == s] or [ran - 1]
                    new = win[i, max(rs)]
                    if planes == "first" and s == 0:
                        new = win[i, 0]
                    put(i, s, new, count)
            else:
                put(i, 0, win[i, 0 if i in m.stages["prelude"] else ran - 1], count)

    def put(i, s, new, count):
        a = [t[:, :, :count] for t in new]
        old = cache.get((i, s))
        cache[i, s] = tuple(a) if old is None else tuple(torch.cat([o, x], 2) for o, x in zip(old, a))

    # prompt
    ids, pos, win = torch.tensor(prompt), torch.arange(len(prompt)), {}
    x = m.embed(ids)[None]
    for i in m.stages["prelude"]:
        x = run(i, x, pos, 0, win)
    for r in range(prefill):
        for i in core:
            x = run(i, x, pos, r, win)
        y = x
        for i in m.stages["coda"]:
            y = run(i, y, pos, r, win)
        x = m.rms(x, m.norm)
    append(win, len(prompt), prefill)
    n_cached = len(prompt)
    # answer
    out, tok, unk, loops, steps = [], [], [], 0, 0
    while True:
        p = next((j for j, u in enumerate(unk) if u), len(unk))
        if len(out) + p >= c.max_new or any(t in eos for t in tok[:p]):
            for t in tok[:p]:
                if t in eos:
                    break
                out.append(t)
            return out[:c.max_new], loops, steps
        grow = max(0, p + min(c.window, c.max_new - len(out) - p) - len(tok))
        tok, unk = tok + [m.mask_id] * grow, unk + [True] * grow
        obs, ms = [j for j, u in enumerate(unk) if not u], [j for j, u in enumerate(unk) if u]
        order = obs + ms
        pos, win, no = torch.tensor([n_cached + j for j in order]), {}, len(obs)
        x = m.embed(torch.tensor([tok[j] for j in order]))[None]
        for i in m.stages["prelude"]:
            x = run(i, x, pos, 0, win)
        cm, tk, sv, steps = [False] * len(ms), [0] * len(ms), torch.ones(len(ms)), steps + 1
        for r in range(D):
            for i in core:
                x = run(i, x, pos, r, win)
            y = x
            for i in m.stages["coda"]:
                y = run(i, y, pos, r, win)
            f, x, loops = m.rms(y, m.norm)[0, no:], m.rms(x, m.norm), loops + 1
            lp = F.linear(f, m.head).float().log_softmax(-1)
            pred, ent = lp.argmax(-1), -(lp.exp() * lp).sum(-1)
            sv = sv * (1 - torch.sigmoid((f.float() @ m.gw.T).squeeze(-1) + m.gb + m.gd[min(r, m.max_depth - 1)]))
            adj = ent + torch.tensor([j - ms[0] for j in ms]) * pen
            left = [j for j in range(len(ms)) if not cm[j]]
            now = left[:1] if c.mode == "left1" else [j for j in left if adj[j] < c.tau]
            for j in now:
                cm[j], tk[j] = True, int(pred[j])
            left = [j for j in left if not cm[j]]
            stop = r == D - 1 or not left or float((1 - sv)[left].mean()) >= c.q
            if stop and not any(cm):
                j = int(adj.argmin())
                cm[j], tk[j] = True, int(pred[j])
            if stop:
                break
            for j in now:
                x[0, no + j] = m.embed(torch.tensor(tk[j]))
        append(win, p, r + 1)
        n_cached, out = n_cached + p, out + tok[:p]
        for a, j in enumerate(ms):
            if cm[a]:
                tok[j], unk[j] = tk[a], False
        tok, unk = tok[p:], unk[p:]
