"""Inference-only forward of the public looped masked-diffusion LMs (LDLM, 1.3B): 8 prelude, 8 looped core, 8 coda layers.

The operations and their precisions follow the authors' code under autocast(bf16): linear layers and attention run in
`dtype`; norms, rotary embeddings, the injection and the residual stream in fp32. The interface is the one
`coal/block.py` expects.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

PART = {"prelude": "prelude", "core": "core_block", "coda": "coda"}


class LDLM:
    has_latent, prompt_is_block_causal, block, max_loops = False, False, 32, 16

    def __init__(self, sd, cfg, device="cuda", dtype=torch.bfloat16):
        assert cfg["causal"] is False, "this must be the bidirectional masked-diffusion checkpoint"
        assert cfg["injection_type"] == "diagonal" and cfg["prelude_norm"] and cfg["tie_embeddings"]
        self.device, self.dtype = torch.device(device), dtype
        self.d, self.H = cfg["n_embd"], cfg["num_attention_heads"]
        self.hd, self.eps, self.max_len = self.d // self.H, cfg["norm_eps"], cfg["block_size"]
        self.n_layers = {"prelude": cfg["n_layers_in_prelude"], "core": cfg["n_layers_in_recurrent_block"], "coda": cfg["n_layers_in_coda"]}
        self.mask_id = cfg["vocab_size"] - 1          # the mask token is the last row of the raw vocabulary
        self.pad_id = 0
        full = lambda k: sd[k].to(self.device, torch.float32)
        low = lambda k: sd[k].to(self.device, dtype)
        self.wte = full("transformer.wte.weight")
        self.head = self.wte.to(dtype)
        self.layers, gi = {}, 0
        for stage, part in PART.items():
            self.layers[stage] = []
            for i in range(self.n_layers[stage]):
                p = f"transformer.{part}.{i}."
                lay = {"n1": full(p + "norm_1.weight"), "n2": full(p + "norm_2.weight"),
                       "q": low(p + "attn.c_q.weight"), "k": low(p + "attn.c_k.weight"),
                       "v": low(p + "attn.c_v.weight"), "o": low(p + "attn.c_proj.weight"),
                       "fc": low(p + "mlp.fc.weight"), "proj": low(p + "mlp.proj.weight")}
                if p + "attn.ve_gate.weight" in sd:
                    lay["gate"], lay["ve"] = low(p + "attn.ve_gate.weight"), full(f"value_embeds.{gi}.weight")
                self.layers[stage].append(lay)
                gi += 1
        self.dt = F.softplus(full("transformer.adapter.dt_bias"))
        self.decay = torch.exp(-self.dt * torch.exp(full("transformer.adapter.A_log")))
        self.B, self.C = low("transformer.adapter.B"), low("transformer.C.weight")
        self.ln_prelude, self.ln_f = full("transformer.ln_prelude.weight"), full("transformer.ln_f.weight")
        fc = sd["freqs_cis"].to(self.device, torch.float32)[0, :, 0]        # (max_len, hd/2, 2)
        self.cos, self.sin = fc[..., 0], fc[..., 1]

    @classmethod
    def load(cls, folder, device="cuda", dtype=torch.bfloat16):
        folder = Path(folder)
        sd = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
        return cls(sd, json.loads((folder / "config.json").read_text()), device, dtype)

    # ---- initial states and unwritten positions --------------------------------------------------
    def sigma(self, written):
        return None

    def start_state(self, shape, generator):
        std = math.sqrt(2 / (5 * self.d))
        return torch.nn.init.trunc_normal_(torch.empty(shape), 0.0, std, -3 * std, 3 * std, generator=generator)

    def blank(self, shape, generator):
        return torch.full(shape, self.mask_id)

    def context(self, ids, sigma):
        return ids                                                          # value embeddings read the tokens in every layer

    @staticmethod
    def spread(ctx, width):
        return ctx

    # ---- the network ----------------------------------------------------------------------------------
    def _lin(self, x, w):
        return F.linear(x.to(self.dtype), w)

    def _rms(self, x, w):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * w

    def rope(self, pos):
        return self.cos[pos][:, None], self.sin[pos][:, None]               # (B, 1, W, hd/2)

    @staticmethod
    def _turn(x, rope):
        c, s = rope
        y = x.float()
        a, b = y[..., 0::2], y[..., 1::2]
        return torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2).type_as(x)

    def _layer(self, lay, x, ids, rope, kv, i, mask):
        B, W, _ = x.shape
        n = self._rms(x, lay["n1"])
        q, k, v = (self._lin(n, lay[z]).view(B, W, self.H, self.hd).transpose(1, 2) for z in "qkv")
        if "gate" in lay:
            g = 2 * torch.sigmoid(self._lin(n[..., :32], lay["gate"]))           # (B, W, H)
            ve = F.embedding(ids, lay["ve"]).view(B, W, self.H, self.hd).transpose(1, 2)
            v = (v + g.transpose(1, 2).unsqueeze(-1) * ve).to(self.dtype)
        q = F.rms_norm(self._turn(q, rope), (self.hd,)).to(self.dtype)
        k = F.rms_norm(self._turn(k, rope), (self.hd,)).to(self.dtype)
        K, V = kv(i, k, v)
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        x = self._lin(o.transpose(1, 2).flatten(2), lay["o"]) + x
        h = self._lin(self._rms(x, lay["n2"]), lay["fc"])
        return self._lin(0.5 * F.relu(h).square(), lay["proj"]) + x

    def _stage(self, stage, x, ids, rope, kv, mask):
        for i, lay in enumerate(self.layers[stage]):
            x = self._layer(lay, x, ids, rope, kv, i, mask)
        return x

    def embed(self, ids):
        return F.embedding(ids, self.wte)

    def prelude(self, x, ctx, rope, kv, mask=None):
        return self._rms(self._stage("prelude", x, ctx, rope, kv, mask), self.ln_prelude)

    def loop(self, h, e, ctx, rope, kv, mask=None):
        return self._stage("core", h * self.decay + self.dt * self._lin(e, self.B), ctx, rope, kv, mask)

    def coda(self, h, ctx, rope, kv, mask=None):
        return self._stage("coda", self._lin(h, self.C), ctx, rope, kv, mask)

    def features(self, x, ctx):
        return self._rms(x, self.ln_f)

    def logits(self, f):
        """Over the real vocabulary: the mask token and the padding rows are dropped."""
        return self._lin(f, self.head).float()[..., :self.mask_id]
