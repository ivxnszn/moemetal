# Preferring experts already in memory

About a quarter of the experts that NemoChonk Nano asks for are not in memory on an 18 GB Mac,
and waiting for them takes about a third of the time of a token. Often the last expert chosen
scores hardly better than one that is already loaded. `LLAMA_MOE_CACHE_PRIOR` lets the loaded
one win when the difference is small.

```json
{ "LLAMA_MOE_CACHE_PRIOR": 0.1 }
```

The value, from `0` (off, the default) to `1`, is added to the selection score of the experts that
the layer keeps. Scores are sigmoids between 0 and 1 plus a learned bias, so with `0.1` a loaded
expert replaces a missing one only if its score is less than 0.1 lower. It applies to NemoChonk
with SSD experts.

**This changes the output.** With `0`, the engine routes exactly as before. The idea comes from
[Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099) (Skliar et al.), which also
showed that it needs no training. It is not new on a Mac either:

- [Slipstream](https://github.com/Schero94/slipstream) has an opt-in Turbo mode that favors experts in memory or
  being prefetched.
- [Expert Sniper](https://github.com/walter-grace/expert-sniper) has an opt-in routing bias, gated on perplexity.
- [expertstream](https://github.com/arancool3000/expertstream) skips missing experts that have a small weight.

What this page adds is an implementation for NemoChonk in this engine, and the measurements below.

## How it works

- Only the choice of experts changes. Their weights in the sum keep the original scores.
- Prompts are routed exactly. The prior applies from the token that starts the answer.
- The GPU adds one row of 512 values per layer before its top 10. The CPU rewrites that row
  after each use, so there is no extra synchronization.
- The bonus goes to the most requested experts of the layer (a decaying count, half-life of 32
  tokens), as many as there are protected slots. It depends on past routes only. Which SSD read
  happens to finish first must not change the text, and two runs gave identical predictions.
  [Prefetch-Steered Routing](https://arxiv.org/abs/2610.34721) makes the same point.

## Speed

800 tokens after one prompt on an M3 Pro with 18 GB, on a charger, 65 protected slots, medians of three runs, 31 December 2026:

| Prior | Speed | Range | Read from SSD |
|---:|---:|---:|---:|
| 0 | 19.6 tok/s | 19.4–19.9 | 84 GiB |
| 0.1 | **25.6 tok/s** | 25.4–25.6 | 41 GiB |
| 0.2 | **27.3 tok/s** | 27.3–27.4 | 28 GiB |

## Quality

The model reads a fixed text one token at a time, with exact routing and then with the prior.
*Loss* is the change in the log loss on the text, with two standard errors. *KL* is how far the
predictions move. *Same first choice* is how often the most likely next token is the same.

Three texts, 6,994 tokens in all: technical English ([architecture.md](../architecture.md), 2,400 tokens), French (2,400) and Python
code (2,194). The French text was written by the model itself, so it is easy to predict. 65 protected slots:

| Text | Prior | Loss | KL | Same first choice |
|---|---:|---:|---:|---:|
| technical English | 0 | reference, 2.381 | | |
| | 0.05 | +0.001 ± 0.006 | 0.007 | 95.4% |
| | 0.1 | +0.006 ± 0.009 | 0.013 | 94.5% |
| | 0.2 | +0.010 ± 0.011 | 0.026 | 91.0% |
| | 0.3 | +0.022 ± 0.018 | 0.042 | 90.2% |
| French | 0 | reference, 0.470 | | |
| | 0.05 | −0.002 ± 0.005 | 0.003 | 98.8% |
| | 0.1 | −0.003 ± 0.004 | 0.005 | 98.6% |
| | 0.2 | +0.002 ± 0.006 | 0.011 | 97.7% |
| | 0.3 | +0.011 ± 0.009 | 0.018 | 97.1% |
| Python code | 0 | reference, 0.419 | | |
| | 0.05 | +0.001 ± 0.007 | 0.003 | 98.8% |
| | 0.1 | −0.002 ± 0.006 | 0.006 | 98.5% |
| | 0.2 | +0.001 ± 0.009 | 0.008 | 98.5% |
| | 0.3 | +0.010 ± 0.012 | 0.014 | 97.5% |
| **All three** | 0.05 | −0.000 ± 0.003 | 0.005 | |
|  | 0.1 | +0.001 ± 0.004 | 0.008 | |
|  | 0.2 | +0.005 ± 0.005 | 0.015 | |
|  | 0.3 | +0.015 ± 0.008 | 0.025 | |

Up to 0.2, no text shows a loss above the error of the measurement. At 0.3, two of the three do. Higher values were tried
earlier on 500 tokens per text: at 1, where memory decides almost everything, the loss rises by 1.9 in English and the model falls apart.

On 40 easy exercises, exact routing, 0.1 and 0.2 all gave 40 correct answers. This rules out a collapse, not a small loss.

With a prior of 0.2 and fewer protected slots, on the first 500 English tokens, in an earlier series (exact routing
does not depend on the slots, so the reference is the same):

| Protected slots | ms per token | Loss | KL |
|---:|---:|---:|---:|
| 65 | 45.7 | −0.012 ± 0.025 | 0.024 |
| 40 | 46.3 | −0.017 ± 0.024 | 0.030 |
| 20 | 52.6 | +0.012 ± 0.028 | 0.036 |
| 6, through the macOS file cache | 55.8 | −0.007 ± 0.017 | 0.019 |

These are single runs, on a Mac with 18 GB: smaller Macs have not been tested.

These texts are short and few, and a small loss on a text does not guarantee the same answers to
hard questions. Keep `0` when exactness matters most.

## Measuring it yourself

`forced-decode` takes the options of a MoEMetal worker and records the predictions:

```sh
cmake --build build --target forced-decode -j 8
git show ff3db5b:docs/architecture.md > /tmp/architecture.md  # the text of the measurements above
export FORCED_TEXT=/tmp/architecture.md FORCED_BEGIN=600 FORCED_N=2400
export LLAMA_MOE_QUIET=1 LLAMA_GPU_KEEPALIVE=0 LLAMA_MOE_DECODE_WINDOW=12 LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=3 LLAMA_MOE_PREFETCH_READ=0 LLAMA_MOE_PROTECTED_SLOTS=65
export LLAMA_MOE_ROUTER_PREFETCH=5
run() {
  build/bin/forced-decode --model "$MODEL" --moe-experts "$EXPERTS" --ctx-size 16384 \
    --prefill-max-tokens 6144 --moe-prefill-bank 512 --moe-decode-bank 0 --n-gpu-layers 99 \
    --flash-attn on --cache-type-k f16 --cache-type-v f16 --threads 5
}
FORCED_OUT=exact.bin run
LLAMA_MOE_CACHE_PRIOR=0.1 FORCED_OUT=prior.bin run
python3 benchmarks/compare-forced.py exact.bin prior.bin
```
