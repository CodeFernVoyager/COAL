"""File names of result files."""
from pathlib import Path

# default decoding rule per model
DECODE = {"alodlm": "left1,q=0.4", "basil": "entropy,k=8,tau=0.3", "ldlm": "top,k=1"}


def kind(base):
    """"ALoDLM-1.7B" -> "alodlm" """
    return base.split("-")[0].lower()


def slug(text):
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in text)


def run_file(out, base, data, name, decode=None, teacher=None, seed=0, direct=False):
    """The result of one policy in run.py: OUT/<base>_<data>_<policy>_<how the tokens are written>_s<seed>.json"""
    given = teacher or ""
    how = given if data.startswith("wiki") else "_".join([decode or DECODE[kind(base)]] + [given if given.startswith("gold") else "forced"] * bool(given))
    return Path(out) / (slug("_".join([base, data] + ["direct"] * direct + [name, how, f"s{seed}"])) + ".json")


def bench_file(out, base, data, name, decode, batch, repeat):
    """The result of one measurement in bench.py"""
    return Path(out) / (slug(f"bench_{base}_{data}_{name}_{decode or DECODE[kind(base)]}_b{batch}_r{repeat}") + ".json")
