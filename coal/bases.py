"""Loads a model (Basil, LDLM or ALoDLM) and decodes with a given cache policy."""
from coal import block, tasks, window
from coal.alodlm import ALoDLM
from coal.basil import Basil
from coal.ldlm import LDLM
from coal.names import kind


class Base:
    """name: a folder in $COAL_DATA, such as ALoDLM-1.7B, basil-1b or ldlm-1.3b-control-anneal-s1337."""

    def __init__(self, name, device="cuda", think=True):
        self.name, self.device, self.kind = name, device, kind(name)
        self.folder, self.think = tasks.DATA / name, think
        self.chat = {"alodlm": tasks.QwenChat, "basil": lambda f: tasks.BasilChat(f, think), "ldlm": tasks.FewShot}[self.kind](self.folder)
        self.model = self.noise = None

    def load(self, seed=0):
        """Loads the weights on first use. The seed fixes the initial states and random tokens (not used by ALoDLM)."""
        if self.model is None:
            self.model = {"alodlm": ALoDLM, "basil": Basil, "ldlm": LDLM}[self.kind].load(self.folder, self.device)
        if self.kind != "alodlm" and (self.noise is None or self.seed != seed):
            self.noise, self.seed = block.Noise(self.model, seed), seed
        return self

    def engine(self, policy, decode, max_new, against=None):
        """against: block models with fixed answers only; a second policy whose predictions are compared with this one."""
        if against:
            return block.Compared(self.model, block.Policy.parse(policy), block.Policy.parse(against), block.Decode.parse(decode, max_new), self.noise)
        if self.kind == "alodlm":
            return window.WindowEngine(self.model, window.Policy.parse(policy), window.Decode.parse(decode, max_new), self.chat.stop)
        return block.BlockEngine(self.model, block.Policy.parse(policy), block.Decode.parse(decode, max_new), noise=self.noise)

    def generate(self, eng, prompts, ids, stop=None, gold=None, when=None):
        """One dict per prompt:
            tokens   everything written, in whole blocks for the block models; `when`: the pass that wrote each token there
            length   tokens of the answer, without the stop token and what follows it
            finished whether the model ended the answer itself
            passes   forwards that wrote tokens: denoising passes, or loops for ALoDLM
            layers   sequential layer calls, work   layer calls x tokens; each [prompt, answer]
            nll      with `gold`: the loss of every token when it was written"""
        stop = self.chat.stop if stop is None else stop
        out = []
        if self.kind == "alodlm":
            for r in eng.generate(prompts, gold=gold):
                n = len(r["tokens"])
                out.append({**r, "length": n, "finished": n < eng.c.max_new, "passes": r["loops"]})
            return out
        for r in eng.generate(prompts, ids, stop, gold, when):
            cost = {k: [r[k][0], r[k][1] + r[k][2]] for k in ("layers", "work")}
            out.append({**r, **cost, "finished": r["length"] < len(r["tokens"])})
        return out
