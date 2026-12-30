"""Inference-only forward of Basil 1B: 2 prelude layers, 5 core layers looped S times, 7 coda layers.

Follows `basil_infer/{dit,model}.py` of the released code. Unwritten positions hold random tokens (there is no mask
token); every layer is conditioned on the noise level sigma; a denoising pass may add the previous pass's last hidden
state ("latent") to the embeddings; the loop state starts from noise, and every loop mixes in the prelude's output.

The interface is the one `coal/block.py` expects. Attention layers hand (k, v) to a callback `kv(i, k, v)`, i being the
index inside the stage, and attend to what it returns.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

NAMES = dict(ada_w="adaLN_modulation.weight", ada_b="adaLN_modulation.bias", qkv="attn_qkv.weight", o="attn_out.weight",
             n1="norm1.weight", n2="norm2.weight", up_w="mlp.0.weight", up_b="mlp.0.bias", down_w="mlp.2.weight",
             down_b="mlp.2.bias")


class Basil:
    has_latent, prompt_is_block_causal = True, True

    def __init__(self, sd, cfg, device="cuda", dtype=torch.bfloat16):
        self.device, self.dtype = torch.device(device), dtype
        self.d, self.H, self.V, self.block = cfg["dim"], cfg["n_heads"], cfg["vocab_size"], cfg["block_size"]
        self.hd, self.eps, self.pad_id = self.d // self.H, cfg["noise_eps"], cfg["pad_token_id"]
        lo, hi, n = cfg["loop_layers"][0], cfg["loop_layers"][-1] + 1, cfg["n_layers"]
        self.max_loops = cfg["loop_train_max_loops"]
        g = lambda k: sd["backbone." + k].to(self.device, dtype)
        layers = [{k: g(f"layers.{i}.{v}") for k, v in NAMES.items()} for i in range(n)]
        self.layers = {"prelude": layers[:lo], "core": layers[lo:hi], "coda": layers[hi:]}
        self.n_layers = {k: len(v) for k, v in self.layers.items()}
        self.emb, self.head = g("tok_embeddings.embedding"), g("output.weight")
        self.sigma_map = [g(f"sigma_map.mlp.{j}.{n}") for j in (0, 2) for n in ("weight", "bias")]
        self.fn, self.fa_w, self.fa_b = g("norm.norm_final.weight"), g("norm.adaLN_modulation.weight"), g("norm.adaLN_modulation.bias")
        self.latent_norm, self.proj = g("loophole_norm.weight"), g("loop_write.proj.weight")
        self.delta = F.softplus(g("loop_write.gate"))
        self.alpha = torch.exp(-self.delta * torch.exp(g("loop_write.log_rate")))
        self.inv = 1.0 / (cfg["rotary_base"] ** (torch.arange(0, self.hd, 2).float() / self.hd)).to(self.device)

    @classmethod
    def load(cls, folder, device="cuda", dtype=torch.bfloat16):
        folder = Path(folder)
        return cls(load_file(str(folder / "model.safetensors")), json.loads((folder / "config.json").read_text()), device, dtype)

    # ---- noise level, initial states and unwritten positions ----------------------------------------
    def sigma(self, written):
        """Noise level of a block in which `written` tokens (a tensor of counts) are final."""
        n = written.clamp_max(self.block - 1).float()                  # the released sampler's times 1, 31/32, ... 1/32
        return -torch.log(self.eps + (1 - self.eps) * n / self.block)

    def start_state(self, shape, generator):
        return torch.randn(shape, generator=generator) * self.d ** -0.5

    def blank(self, shape, generator):
        return torch.randint(0, self.V, shape, generator=generator)

    def context(self, ids, sigma):
        """Conditioning of every layer. sigma: (B, W), or (B, 1) when all tokens of a row share it."""
        fr = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32, device=self.device) / 128)
        a = sigma.reshape(-1, 1).float() * fr
        e = torch.cat([a.cos(), a.sin()], -1).to(self.dtype)
        w0, b0, w1, b1 = self.sigma_map
        return F.silu(F.linear(F.silu(F.linear(e, w0, b0)), w1, b1).view(*sigma.shape, -1))

    @staticmethod
    def spread(ctx, width):
        """One row of conditioning per token."""
        return ctx.expand(-1, width, -1)

    # ---- the network -----------------------------------------------------------------------------------
    def rope(self, pos):
        a = pos.float()[..., None] * self.inv
        return a.cos().to(self.dtype)[:, None], a.sin().to(self.dtype)[:, None]                # (B, 1, W, hd/2)

    def _layer(self, lay, x, ctx, rope, kv, i, mask):
        B, W, _ = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = F.linear(ctx, lay["ada_w"], lay["ada_b"]).chunk(6, -1)
        h = F.layer_norm(x, (self.d,), lay["n1"]) * (1 + sc1) + sh1
        q, k, v = F.linear(h, lay["qkv"]).view(B, W, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)
        c, s = rope

        def turn(z):
            a, b = z.chunk(2, -1)
            return torch.cat([a * c - b * s, a * s + b * c], -1)
        K, V = kv(i, turn(k), v)
        o = F.scaled_dot_product_attention(turn(q), K, V, attn_mask=mask)
        x = x + g1 * F.linear(o.transpose(1, 2).reshape(B, W, -1), lay["o"])
        h = F.layer_norm(x, (self.d,), lay["n2"]) * (1 + sc2) + sh2
        return x + g2 * F.linear(F.gelu(F.linear(h, lay["up_w"], lay["up_b"]), approximate="tanh"), lay["down_w"], lay["down_b"])

    def _stage(self, stage, x, ctx, rope, kv, mask):
        for i, lay in enumerate(self.layers[stage]):
            x = self._layer(lay, x, ctx, rope, kv, i, mask)
        return x

    def embed(self, ids):
        return F.embedding(ids, self.emb)

    def add_latent(self, x, latent):
        return x + F.layer_norm(latent, (self.d,), self.latent_norm)

    def prelude(self, x, ctx, rope, kv, mask=None):
        return self._stage("prelude", x, ctx, rope, kv, mask)

    def loop(self, h, e, ctx, rope, kv, mask=None):
        return self._stage("core", self.alpha * h + self.delta * F.linear(e, self.proj), ctx, rope, kv, mask)

    def coda(self, h, ctx, rope, kv, mask=None):
        """The last hidden state, which is also the latent of the next pass."""
        return self._stage("coda", h, ctx, rope, kv, mask)

    def features(self, x, ctx):
        """What the output head reads."""
        sh, sc = F.linear(ctx, self.fa_w, self.fa_b).chunk(2, -1)
        return F.layer_norm(x, (self.d,), self.fn) * (1 + sc) + sh

    def logits(self, f):
        return F.linear(f, self.head).float()
