import pytest
import torch

torch.set_num_threads(1)

from coal.window import Decode, Policy, WindowEngine
from tests.tiny_alodlm import reference, tiny

PROMPTS = [[3, 7, 9, 20, 11], [5, 6, 30, 31, 32, 33, 34, 40, 41], [8] * 3, [12, 13, 50, 2, 4, 6, 1]]


@pytest.mark.parametrize("planes", ["matched", "single", "first"])
@pytest.mark.parametrize("mode", ["left1", "entropy"])
@pytest.mark.parametrize("shape", [(5, 1, 4), (3, 0, 3)])          # with and without prelude and coda
def test_batch_equals_plain_decoder(planes, mode, shape):
    m = tiny(*shape)
    c = Decode(mode=mode, q=0.6, tau=2.0, window=6, max_new=40)
    eos = {17}
    got = WindowEngine(m, Policy(planes), c, eos).generate(PROMPTS)
    for p, g in zip(PROMPTS, got):
        toks, loops, steps = reference(m, p, c, planes, eos=eos)
        assert g["tokens"] == toks and g["loops"] == loops and g["steps"] == steps
        assert sum(g["by_loop"]) >= len(toks)


@pytest.mark.parametrize("prefill,depth", [(1, 4), (2, 3), (4, 1)])
def test_fewer_loops(prefill, depth):
    m, c = tiny(), Decode(mode="entropy", q=0.7, tau=2.0, window=6, max_new=30)
    for planes in ("matched", "single"):
        got = WindowEngine(m, Policy(planes, prefill=prefill, depth=depth), c, {17}).generate(PROMPTS)
        for p, g in zip(PROMPTS, got):
            assert g["tokens"] == reference(m, p, c, planes, prefill, depth, eos={17})[0]


@pytest.mark.parametrize("planes", ["matched", "single", "first"])
@pytest.mark.parametrize("upto", [1, 2, 3])
def test_no_later_loop_in_the_cache(planes, upto):
    m, c = tiny(), Decode(mode="entropy", q=0.7, tau=2.0, window=6, max_new=30)
    got = WindowEngine(m, Policy(planes, upto=upto), c, {17}).generate(PROMPTS)
    assert all(g["tokens"] == reference(m, p, c, planes, upto=upto, eos={17})[0] for p, g in zip(PROMPTS, got))
    assert upto == 3 or [g["tokens"] for g in got] != [g["tokens"] for g in WindowEngine(m, Policy(planes), c, {17}).generate(PROMPTS)]


def test_carry_does_not_depend_on_the_batch():
    m, c = tiny(), Decode(mode="entropy", q=0.6, tau=2.0, window=6, max_new=30)
    pol = Policy("single", carry="step")
    together = WindowEngine(m, pol, c, {17}).generate(PROMPTS)
    alone = [WindowEngine(m, pol, c, {17}).generate([p])[0] for p in PROMPTS]
    assert [g["tokens"] for g in together] == [g["tokens"] for g in alone]


@pytest.mark.parametrize("mode", ["left1", "entropy"])
def test_teacher_forcing_reproduces_free_decoding(mode):
    m, c = tiny(), Decode(mode=mode, q=0.6, tau=2.0, window=6, max_new=25)
    for pol in (Policy(), Policy("single", carry="step")):
        free = WindowEngine(m, pol, c, set()).generate(PROMPTS)
        forced = WindowEngine(m, pol, c, set()).generate(PROMPTS, gold=[g["tokens"] for g in free])
        for a, b in zip(free, forced):
            assert (a["tokens"], a["loops"], a["steps"], a["by_loop"]) == (b["tokens"], b["loops"], b["steps"], b["by_loop"])
            assert len(b["nll"]) == 25 and min(b["nll"]) > 0 and max(b["at_loop"]) < 4


def test_several_tokens_per_loop():
    m, gold = tiny(), [[4, 5, 6, 7, 8, 9, 10, 11, 12, 13]] * 4
    one = WindowEngine(m, Policy(depth=2), Decode(mode="leftk", k=1, q=1.0, window=6), set()).generate(PROMPTS, gold=gold)
    two = WindowEngine(m, Policy(depth=2), Decode(mode="leftk", k=2, q=1.0, window=6), set()).generate(PROMPTS, gold=gold)
    assert all(g["loops"] == 10 for g in one) and all(g["loops"] <= 6 for g in two)
    assert all(g["tokens"] == gold[0] for g in one + two)
