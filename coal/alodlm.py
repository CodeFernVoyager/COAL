"""Inference-only forward of ALoDLM (1.7B and 8B): Qwen3 layers split into prelude, looped core and coda.

Follows `alodlm/model.py` and `alodlm/inference.py` of the released code. Between two loops the state goes through the
model's final RMSNorm; the exit gate and the output head read the normed output of the coda.
Every attention layer hands its (k, v) to a callback `kv(k, v)` and attends to what the callback returns.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

NAMES = dict(n1="input_layernorm", n2="post_attention_layernorm", q="self_attn.q_proj", k="self_attn.k_proj",
             v="self_attn.v_proj", o="self_attn.o_proj", qn="self_attn.q_norm", kn="self_attn.k_norm",
             gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")


class ALoDLM:
    def __init__(self, sd, gate, cfg, loop, device="cuda", dtype=torch.bfloat16):
        self.device, self.dtype = torch.device(device), dtype
        self.d, self.HQ, self.HK = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd, self.eps = cfg["head_dim"], cfg["rms_norm_eps"]
        self.group = self.HQ // self.HK
        n = cfg["num_hidden_layers"]
        self.max_depth, self.mask_id = loop["max_depth"], loop["mask_token_id"]
        self.stages = {"prelude": range(0, loop["loop_start"]), "core": range(loop["loop_start"], loop["loop_end"]),
                       "coda": range(loop["loop_end"], n)}
        g = lambda k: sd[k].to(self.device, dtype)
        self.emb, self.head, self.norm = g("model.embed_tokens.weight"), g("lm_head.weight"), g("model.norm.weight")
        self.layers = [{k: g(f"model.layers.{i}.{v}.weight") for k, v in NAMES.items()} for i in range(n)]
        self.inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, self.hd, 2).float() / self.hd)).to(self.device)
        self.gw, self.gb = gate["net.weight"].to(self.device).float(), gate["net.bias"].to(self.device).float()
        self.gd = gate["depth_bias"].to(self.device).float()

    @classmethod
    def load(cls, folder, device="cuda", dtype=torch.bfloat16):
        folder = Path(folder)
        sd = {}
        for f in sorted(folder.glob("*.safetensors")):
            sd.update(load_file(str(f)))
        gate = torch.load(folder / "exit_gate.pt", map_location="cpu", weights_only=True)
        read = lambda n: json.loads((folder / n).read_text())
        return cls(sd, gate, read("config.json"), read("alodlm_config.json"), device, dtype)

    # ---- pieces ----------------------------------------------------------------------------------
    def rms(self, x, w):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(self.dtype) * w

    def rope(self, pos):
        a = pos[..., None].float() * self.inv
        return a.cos()[:, None], a.sin()[:, None]                      # (B, 1, T, hd/2)

    def rotate(self, x, rope):
        c, s = rope
        a, b = x.float().chunk(2, -1)
        return torch.cat([a * c - b * s, b * c + a * s], -1).to(self.dtype)

    def layer(self, i, x, rope, kv, mask):
        """mask: (B, 1, group * T, L) or None; one key head serves `group` query heads, folded into the length axis."""
        lay = self.layers[i]
        B, T, _ = x.shape
        h = self.rms(x, lay["n1"])
        q = self.rms(F.linear(h, lay["q"]).view(B, T, self.HQ, self.hd), lay["qn"]).transpose(1, 2)
        k = self.rms(F.linear(h, lay["k"]).view(B, T, self.HK, self.hd), lay["kn"]).transpose(1, 2)
        v = F.linear(h, lay["v"]).view(B, T, self.HK, self.hd).transpose(1, 2)
        K, V = kv(self.rotate(k, rope), v)
        q = self.rotate(q, rope).reshape(B, self.HK, self.group * T, self.hd)
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask).reshape(B, self.HQ, T, self.hd)
        x = x + F.linear(o.transpose(1, 2).flatten(2), lay["o"])
        h = self.rms(x, lay["n2"])
        return x + F.linear(F.silu(F.linear(h, lay["gate"])) * F.linear(h, lay["up"]), lay["down"])

    def embed(self, ids):
        return F.embedding(ids, self.emb)

    def hazard(self, feat, depth):
        """Exit probability of every token; depth: (B,) loop index of every row."""
        return torch.sigmoid((feat.float() @ self.gw.T).squeeze(-1) + self.gb + self.gd[depth][:, None])
