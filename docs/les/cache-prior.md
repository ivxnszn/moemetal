# Preferring experts already in memory

About a quarter of the experts that NemoChonk Nano asks for are not in memory on an 18 GB Mac,
and reading them from the SSD takes most of the time of a token. Often the last expert chosen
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

An 800-token story on an M3 Pro with 18 GB, plugged in, 65 protected slots, medians of three runs:

| Prior | Speed | Range | Read from SSD |
|---:|---:|---:|---:|
| 0 | 15.4 tok/s | 15.3–15.5 | 128 GiB |
| 0.1 | **20.9 tok/s** | 20.8–21.0 | 64 GiB |
| 0.2 | **22.9 tok/s** | 22.8–22.9 | 45 GiB |

## Quality

The model reads a fixed text one token at a time, with exact routing and then with the prior.
*Loss* is the change in the log loss on the text, with two standard errors. *KL* is how far the
predictions move. *Same first choice* is how often the most likely next token is the same.

2,400 tokens of technical English ([architecture.md](../architecture.md), after 600 tokens of prompt):

| Prior | ms per token | Loss | KL | Same first choice |
|---:|---:|---:|---:|---:|
| 0 | 72.2 | reference, 2.381 | | |
| 0.1 | 50.7 | +0.006 ± 0.009 | 0.013 | 94.5% |
| 0.2 | 46.2 | +0.010 ± 0.011 | 0.026 | 91.0% |
| 0.4 | 43.6 | +0.045 ± 0.024 | 0.076 | 87.5% |

The first 500 tokens of the same text, and 500 tokens of French answers that the model itself wrote:

| Prior | English: loss, KL | French: loss, KL |
|---:|---:|---:|
| 0.02 | −0.010 ± 0.008, 0.004 | −0.001 ± 0.003, 0.001 |
| 0.05 | −0.010 ± 0.017, 0.007 | −0.002 ± 0.005, 0.001 |
| 0.1 | −0.012 ± 0.021, 0.013 | −0.001 ± 0.003, 0.001 |
| 0.2 | −0.012 ± 0.025, 0.024 | −0.000 ± 0.003, 0.003 |
| 0.3 | −0.011 ± 0.038, 0.043 | |
| 0.4 | | +0.002 ± 0.005, 0.005 |
| 0.5 | +0.041 ± 0.066, 0.128 | |
| 1 | **+1.917 ± 0.360**, 1.921 | **+0.245 ± 0.169**, 0.267 |

Up to 0.2 the loss on the text does not change by more than the error of the measurement. At 0.4 it does,
and at 1, where memory decides almost everything, the model falls apart.

With a prior of 0.2 and fewer protected slots, on the first 500 English tokens (exact routing
does not depend on the slots, so the reference is the same):

| Protected slots | ms per token | Loss | KL |
|---:|---:|---:|---:|
| 65 | 45.7 | −0.012 ± 0.025 | 0.024 |
| 40 | 46.3 | −0.017 ± 0.024 | 0.030 |
| 20 | 52.6 | +0.012 ± 0.028 | 0.036 |
| 6, `LLAMA_MOE_F_NOCACHE` removed | 55.8 | −0.007 ± 0.017 | 0.019 |

These are single runs, on a Mac with 18 GB: smaller Macs have not been tested.

These texts are short and few, and a small loss on a text does not guarantee the same answers to
hard questions. Tests on exercises are not finished. Keep `0` when exactness matters most.

## Measuring it yourself

`forced-decode` takes the options of a MoEMetal worker and records the predictions:

```sh
cmake --build build --target forced-decode -j 8
export FORCED_TEXT=docs/architecture.md FORCED_BEGIN=600 FORCED_N=2400
export LLAMA_MOE_QUIET=1 LLAMA_GPU_KEEPALIVE=0 LLAMA_MOE_DECODE_WINDOW=12 LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=3 LLAMA_MOE_PREFETCH_READ=0 LLAMA_MOE_PROTECTED_SLOTS=65
export LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_ROUTER_PREFETCH=5
run() {
  build/bin/forced-decode --model "$MODEL" --moe-experts "$EXPERTS" --ctx-size 16384 \
    --prefill-max-tokens 6144 --moe-prefill-bank 512 --moe-decode-bank 0 --n-gpu-layers 99 \
    --flash-attn on --cache-type-k f16 --cache-type-v f16 --threads 5
}
FORCED_OUT=exact.bin run
LLAMA_MOE_CACHE_PRIOR=0.1 FORCED_OUT=prior.bin run
python3 benchmarks/compare-forced.py exact.bin prior.bin
```
