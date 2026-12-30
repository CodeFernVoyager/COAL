import pytest
import torch

torch.set_num_threads(1)

from coal.block import BlockEngine, Compared, Decode, Noise, Policy
from tests.tiny_block import reference, tiny_basil, tiny_ldlm

g = torch.Generator().manual_seed(1)
PROMPTS = {"basil": [torch.randint(0, 60, (n,), generator=g).tolist() for n in (16, 8, 24, 8)],
           "ldlm": [torch.randint(0, 60, (n,), generator=g).tolist() for n in (11, 5, 24, 9)]}
MODELS = {"basil": tiny_basil(), "ldlm": tiny_ldlm()}
POLICIES = ["matched", "single", "first", "matched,S=2,write=2", "single,S=2,first=3,start=warm", "matched,S=1,first=3,start=warm",
            "single,S=2,first=4,start=warm,commit=joint", "single,S=1,first=3,start=warm,commit=joint,settle=2",
            "single,S=1,first=3,start=warm,commit=joint,settle=2,prewarm=4", "single,S=2,start=warm,commit=joint,c=2,prewarm=3",
            "single,S=1,first=4,start=warm,commit=none", "single,S=1,first=4,start=warm,commit=none,prewarm=5",
            "matched,commit=none", "matched,freeze=1", "single,S=1,first=4,start=warm,commit=joint,c=4,freeze=1",
            "single,S=1,first=3,start=warm,commit=joint,c=3,reset=1,prewarm=4", "single,S=2,first=2,start=warm,commit=joint,c=5,settle=3,reset=1",
            "single,S=1,first=4,start=warm,commit=joint,c=4,settle=5,reset=1,prewarm=6", "single,S=1,first=4,start=warm,commit=joint,c=3,settle=3,freeze=1",
            "single,S=1,first=2,start=warm", "single,S=1,first=3,start=warm,commit=joint,reset=1", "single,S=1,first=4,start=warm,commit=joint,settle=3,c=2,reset=1",
            "single,S=3,commit=joint,c=3,reset=1",
            "single,S=1,first=4,start=warm,commit=joint,c=4,reset=1,more=3,nats=0.5", "single,S=1,first=4,start=warm,commit=joint,c=4,reset=1,more=4,eps=0.25",
            "matched,S=1,more=4,eps=0.4", "single,S=1,first=4,start=warm,commit=joint,c=4,reset=1,more=4,nats=0.5,grow=2",
            "single,S=1,first=4,start=warm,commit=joint,c=2,settle=4,more=4,nats=1.5,grow=1.5,eps=0.25", "single,S=2,first=2,start=warm,commit=joint,c=3,settle=3,more=4,nats=0.5,prewarm=2"]


@pytest.mark.parametrize("text", POLICIES)
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("dec", [Decode("top", 2, max_new=32), Decode("entropy", 4, 2.6, max_new=32)])
def test_batch_equals_plain_decoder(name, text, dec):
    m, p, stop = MODELS[name], Policy.parse(text), {17}
    noise = Noise(m, 3, size=512)
    got = BlockEngine(m, p, dec, noise=noise).generate(PROMPTS[name], [5, 6, 7, 8], stop)
    for x, item, r in zip(PROMPTS[name], [5, 6, 7, 8], got):
        tokens, when, passes = reference(m, x, item, p, dec, noise, stop)
        assert r["tokens"] == tokens and r["when"] == when and r["passes"] == passes


@pytest.mark.parametrize("text", POLICIES[:6] + POLICIES[10:])
@pytest.mark.parametrize("name", MODELS)
def test_teacher_forcing_reproduces_free_decoding(name, text):
    m, p, dec = MODELS[name], Policy.parse(text), Decode("entropy", 4, 2.6, max_new=24)
    free = BlockEngine(m, p, dec).generate(PROMPTS[name], [5, 6, 7, 8], {17})
    forced = BlockEngine(m, p, dec).generate(PROMPTS[name], [5, 6, 7, 8], {17}, [r["tokens"] for r in free], [r["when"] for r in free])
    for a, b in zip(free, forced):
        assert all(a[k] == b[k] for k in ("tokens", "when", "passes", "layers", "work", "length"))
        assert min(b["nll"]) > 0


@pytest.mark.parametrize("name", MODELS)
def test_no_cache_gives_same_answers(name):
    m, dec = MODELS[name], Decode("entropy", 4, 2.6, max_new=32)
    a, b = (BlockEngine(m, Policy.parse(x), dec).generate(PROMPTS[name], [5, 6, 7, 8], {17}) for x in ("matched", "matched,cache=0"))
    for x, y in zip(a, b):
        assert x["tokens"] == y["tokens"] and x["when"] == y["when"] and x["work"][1] < y["work"][1]


def test_costs():
    """One block after an 8-token prompt, 4 passes of 2 tokens: count the layers by hand."""
    m = MODELS["basil"]                                   # 1 prelude, 2 core, 2 coda layers
    r = BlockEngine(m, Policy(), Decode("top", 2, max_new=16)).generate([[3] * 8], [0])[0]
    assert r["passes"] == 8 and r["layers"] == [11, 8 * 11, 11] and r["work"] == [88, 8 * 88, 88]
    p = Policy.parse("single,S=1,first=4,start=warm,commit=joint,settle=3")
    r = BlockEngine(m, p, Decode("top", 2, max_new=16)).generate([[3] * 8], [0])[0]
    assert r["layers"] == [11, 2 * 11 + 6 * 5, 0] and r["work"] == [88, 2 * 88 + 6 * 40 + 3 * 5, 0]


@pytest.mark.parametrize("name", MODELS)
def test_reading_other_loops(name):
    """Within the first block, reading the last loop's copy is the single cache; a mix of two loops is neither of them."""
    m, dec = MODELS[name], Decode("top", 2, max_new=8)
    run = lambda text: [r["nll"] for r in BlockEngine(m, Policy.parse(text), dec).generate(PROMPTS[name], [5, 6, 7, 8], gold=gold, when=when)]
    free = BlockEngine(m, Policy(), dec).generate(PROMPTS[name], [5, 6, 7, 8])
    gold, when = [r["tokens"] for r in free], [r["when"] for r in free]
    close = lambda a, b: torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-4)
    first, last = run("matched,S=1,write=4,k_loop=1,v_loop=1"), run("matched,S=1,write=4,k_loop=4,v_loop=4")
    assert close(last, run("single,S=1,write=4")) and not close(first, last)
    mixed = run("matched,S=1,write=4,k_loop=4,v_loop=1")
    assert not close(mixed, first) and not close(mixed, last)


@pytest.mark.parametrize("name", MODELS)
def test_comparing_two_policies(name):
    """Zero against itself, positive against another one, and the answers and costs are those of the policy alone."""
    m, dec, noise = MODELS[name], Decode("entropy", 4, 2.6, max_new=24), Noise(MODELS[name], 0, size=512)
    a, b = Policy(), Policy.parse("single,S=1,first=3,start=warm,commit=joint,c=3,reset=1,prewarm=4")
    free = BlockEngine(m, a, dec, noise=noise).generate(PROMPTS[name], [5, 6, 7, 8], {17})
    given = PROMPTS[name], [5, 6, 7, 8], (), [r["tokens"] for r in free], [r["when"] for r in free]
    for p in (a, b):
        alone, both = BlockEngine(m, p, dec, noise=noise).generate(*given), Compared(m, p, a, dec, noise).generate(*given)
        for x, y in zip(alone, both):
            assert all(x[k] == y[k] for k in ("tokens", "when", "passes", "layers", "work", "nll"))
            assert (y["same"] == 1 and abs(y["kl"]) < 1e-3) if p == a else (0 <= y["same"] < 1 and y["kl"] > 1e-3)
