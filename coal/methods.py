"""Named decoding methods. A method is a cache policy string for the block engine (Basil, LDLM) or the window engine
(ALoDLM); see `coal/block.py` and `coal/window.py` for the settings.

A name can be followed by single-setting overrides: "coal-1,reset=0" runs one loop per step without restarting
just-written tokens, "coal-1,planes=matched" does the same with one KV copy per loop.
"""

BASIL = "single,S={},start=warm,first=4,reset=1,commit=joint,c=4"
LDLM = "single,S={},start=warm,first=8,write=8,commit=joint,c=4,settle=4"
# rules for extra loops within a step
SURPRISAL = {"basil": ",more=4,nats=0.5", "ldlm": ",more=4,nats=2"}   # surprisal of the tokens written in the previous step
CHANGE = {"basil": ",more=4,eps=0.2", "ldlm": ",more=8,eps=0.1"}      # relative state change at open positions (as in LoopMDM)

METHODS = {
    "basil": {
        "standard": "matched",                               # released decoder: restart every step, one KV copy per loop
        "standard-2": "matched,S=2,write=2",
        "standard-1": "matched,S=1,write=1",
        "loopmdm": "matched,S=1" + CHANGE["basil"],          # LoopMDM stopping rule
        "last-loop": "single",                               # restart every step, cache the last loop only
        "last-loop-1": "single,S=1,first=4",                 # Loop Behind: one cold loop per step on the last-loop cache
        "two-copies": "first",                               # loop-1 copy plus a shared copy (Continuous Depth Batching)
        "carry-1": "matched,S=1,start=warm,first=4",         # carry all states, per-loop cache (Don't Restart the Loop)
        "cofre-1": "matched,S=1,start=warm,first=4,reset=1",  # carry states, restart just-written tokens (CoFRe)
        "coal": BASIL.format(1) + CHANGE["basil"],
        "coal-1": BASIL.format(1),
        "coal-2": BASIL.format(2),
        "coal-surprisal": BASIL.format(1) + SURPRISAL["basil"],
    },
    "ldlm": {
        "standard": "matched,S=8,write=8",
        "standard-4": "matched,S=4,write=4",
        "standard-2": "matched,S=2,write=2",
        "standard-1": "matched,S=1,write=1",
        "loopmdm": "matched,S=1,write=8" + CHANGE["ldlm"],
        "last-loop": "single,S=8,write=8",
        "last-loop-1": "single,S=1,first=8,write=8",
        "two-copies": "first,S=8,write=8",
        "carry-1": "matched,S=1,start=warm,first=8,write=8",
        "cofre-1": "matched,S=1,start=warm,first=8,write=8,reset=1",
        "coal": LDLM.format(1) + SURPRISAL["ldlm"],
        "coal-1": LDLM.format(1),
        "coal-2": LDLM.format(2),
        "coal-4": LDLM.format(4),
        "coal-change": LDLM.format(1) + CHANGE["ldlm"],
    },
    "alodlm": {
        "standard": "matched",
        "standard-2": "matched,depth=2,prefill=2",           # at most two loops per outer step
        "last-loop": "single",
        "two-copies": "first",
        "carry": "matched,carry=step",
        "coal": "first,upto=2",                              # cache loops 1 and 2; the authors' schedule otherwise
        "coal-one": "single,upto=2",                         # cache loop 2 only
    },
}


def resolve(base, name):
    """Policy string of a method name on this model; anything else is returned as a policy string."""
    head, *changes = name.split(",")
    policy = METHODS[base.split("-")[0].lower()].get(head)
    if policy is None:
        return name
    for c in changes:                                        # a later setting overrides an earlier one
        policy = ",".join([c[7:], *policy.split(",")[1:]]) if c.startswith("planes=") else f"{policy},{c}"
    return policy
