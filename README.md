# COAL: Cache Once, Adapt Loops

Training-free decoding for looped diffusion language models. COAL carries loop states across denoising steps, keeps one
KV copy per layer instead of one per loop, and runs extra loops only when the states have not settled. For models
converted from autoregressive LMs (ALoDLM), whose written tokens encode the next token, it caches loops 1 and 2 and keeps
the original decoding schedule.

Supported models: Basil 1B, LDLM 1.3B, ALoDLM 1.7B and 8B.

![Overview of COAL](assets/teaser.png)

**Figure 1.** (A) The default decoder restarts every denoising step from noise and runs all loops; reading the deepest
KV cache with a single cold loop, the remedy used by autoregressive looped models, loses accuracy on Basil and nearly
triples the loss on LDLM. (B) COAL probes a model once to choose its setting, then carries loop states, keeps one KV copy
per layer and adds loops only when a step is unsettled. Bottom: accuracy against layers per token on Basil, layers and
KV copies per token relative to the default decoder, and accuracy change with 95% confidence intervals.

![Mechanism of COAL](assets/pipeline.png)

**Figure 2.** (a) One block decoded step by step under the surprisal rule: the first step runs four loops from noise,
later steps carry the states and run one loop, except after a surprising commitment. (b) Within a step, the shared block
reads and overwrites one KV copy per layer. (c) The surprisal of the previous commitments bounds how far the predictions
at open positions can move. (d) A finished block is recomputed inside the next block's first step and then frozen.
(e) ALoDLM keeps its loop-1 and loop-2 copies, because deeper copies make the token being written skip its successor.

## Setup

```bash
pip install -r requirements.txt
export COAL_DATA=/path/to/data        # default: ./data
python download.py data basil-1b ALoDLM-1.7B ldlm-1.3b-control-anneal-s1337
```

`python download.py main` fetches the data and the three main models (about 15 GB). Checksums are verified after download.

## Usage

Compare methods on a benchmark (the first policy is the baseline for the paired differences that are printed):

```bash
python run.py --base basil-1b --data gsm8k-test --policies "standard;coal" --out runs
python run.py --base ALoDLM-1.7B --data math500-test --max_new 4096 --policies "standard;coal" --out runs
python run.py --base ALoDLM-1.7B --data gsm8k-test --decode "entropy,q=0.4,tau=0.4" --policies "standard;coal" --out runs
```

Per-token loss on fixed answers (LDLM on WikiText-103, tokens revealed in random order, 4 per step):

```bash
python run.py --base ldlm-1.3b-control-anneal-s1337 --data wiki-test:0:60 --max_new 256 \
  --teacher order,k=4 --policies "standard;coal" --out runs
```

Speed and memory:

```bash
python bench.py --base basil-1b --policies "standard;coal" --batch 1,8,64 --out runs/speed
```

`scripts/main_table.sh` and `scripts/speed.sh` run the full comparisons. Each run writes one JSON per method to `--out`
and skips methods whose file already exists.

`--data` accepts `gsm8k-test`, `math500-test`, `mbpp-test`, `humaneval-test`, `gsm8k-train:START:N`,
`math-train:START:N` and `wiki-{validation,test}:START:N`.

## Methods

`--policies` takes method names from `coal/methods.py` or raw policy strings, separated by `;`. A name can be followed by
overrides, e.g. `coal,reset=0`.

| Name | Description |
|---|---|
| `standard` | Released decoder: every step restarts from noise and runs all loops; one KV copy per loop |
| `standard-N` | The same with N loops per step |
| `loopmdm` | LoopMDM stopping rule on the released decoder |
| `last-loop` | Restart every step, cache only the last loop |
| `last-loop-1` | Loop Behind: one loop per step from noise, reading the last-loop cache |
| `two-copies` | Loop-1 copy plus one shared copy |
| `carry-1`, `cofre-1` | Carry loop states across steps with a per-loop cache (all states / restart just-written tokens) |
| `coal` | COAL with adaptive loops (state change on Basil, surprisal on LDLM) |
| `coal-N` | COAL with N fixed loops per step |
| `coal-one` | ALoDLM only: cache loop 2 only |

Policy settings are documented in `coal/block.py` (Basil, LDLM) and `coal/window.py` (ALoDLM).

## Probes

```bash
python probe_drift.py --base basil-1b --data gsm8k-test:0:200 --out runs/drift.json
python probe_restart.py --base basil-1b --data gsm8k-test:0:100 --teacher runs/<file>.texts.gz --out runs/restart.json
python probe_alodlm.py --base ALoDLM-1.7B --data gsm8k-test --teacher runs/<file>.texts.gz --out runs/map.json
```

`probe_drift.py` measures what a written token's state predicts (the token itself or the next one) and how keys and
values change across loops. `probe_restart.py` compares carrying, restarting and selectively restarting loop states.
`probe_alodlm.py` measures which loop's cache ALoDLM can read.

## Code

| Path | Contents |
|---|---|
| `coal/basil.py`, `coal/ldlm.py`, `coal/alodlm.py` | Inference-only forward passes of the three model families |
| `coal/block.py` | Block-wise decoding engine with configurable KV copies, state carrying and adaptive loops |
| `coal/window.py` | Sliding-window decoding engine for ALoDLM |
| `coal/methods.py` | Named methods |
| `coal/tasks.py` | Benchmarks, prompts and scoring |
| `run.py`, `bench.py` | Evaluation and speed measurement |
| `tests/` | Batched engines checked against plain reference decoders on tiny random models |

## Tests

```bash
python -m pytest -q tests
```

The engine tests run on CPU. The task tests are skipped until the data is downloaded. Code answers are
executed with `resource` limits, which require Linux.

## License

The code is released under the MIT License. Model weights and datasets keep their own licenses; ALoDLM is CC BY-NC 4.0.

## Citation

If you find COAL useful in your research, please consider citing:

```bibtex
@article{lu2026cache,
  title   = {Cache Once, Adapt Loops in Looped Diffusion Language Models},
  author  = {Lu, Qi and Zhu, Wenrui and Zhu, Yiran and Li, Zilin and Wang, Xuran and
             Song, Chuhan and Zhao, Yucheng and Yang, Wei and Ye, Wencheng and
             Lu, Yinqiao and others},
  journal = {arXiv preprint arXiv:2612.48709},
  year    = {2026}
}
```
