# MoEMetal

**Chat with a 95B Mistral model on an 18 GB MacBook.**

MoEMetal runs mixture-of-experts models larger than the memory of an Apple Silicon Mac, by reading
experts from the SSD while the GPU works. It is tuned for **NemoChonk Nano 95B-A7B** (Mistral 5 Nano
Preview), a 37 GiB file on a machine with 18 GB of memory.

It is a fork of [MoEShift](https://github.com/davide-troiani/moeshift) by Davide Troiani, which did the
hard part: streaming experts from the SSD into Metal. The table compares the two on the same Mac.

| M3 Pro, 18 GB | MoEShift | MoEMetal, 18 GB preset | Change |
|---|---:|---:|---:|
| Wait before the 4th message of a chat | 5.7 s | **0.8 s** ([with read-ahead](docs/les/chat-turns.md)), 4.2 s without | −86% |
| Writing, 800-token story | 13.5 tok/s | **15.6 tok/s** | +15% |
| Writing, in the same chat | 11.1–12.2 tok/s | **13.9–14.5 tok/s** | +18% to +29% |
| Writing, after a [5,984-token prompt](benchmarks/long.json) | 11.3 tok/s | **13.3 tok/s** | +17% |
| Peak engine memory, short prompt | **1.8 GiB** | 5.7 GiB | |

Medians of three runs on an M3 Pro (11 CPU cores, 14 GPU cores), plugged in, IQ3_S, temperature 0,
context 16,384. MoEShift is commit 485b8f2 with the expert settings of its NemoChonk preset (6 protected
slots, keepalive on) and prompt batches of 2,048 tokens, not the 6,144 of that preset, so the time to
read long prompts is not compared here. The macOS file cache was emptied of the model before every run, otherwise a
repeated prompt looks faster than it is. Two identical builds differ by up to 3% from one launch
to the next. On the story and the long prompt, both engines generated identical text. In chats
the text can differ, because prompts are split differently and rounding changes.

**Correction, 30 December 2026.** The writing speeds above were measured while other programs used part of the memory. On the same
Mac with those programs closed, MoEShift gets faster, because macOS then keeps part of the model in free memory:
15.7 tok/s on the story (14.1–16.7, five runs), against 16.1 (15.4–16.1) for this preset, which reads around that cache.
**With exact text, this preset is then hardly faster than MoEShift.** The cache prior below keeps its advantage: 22.7 tok/s at 0.1
and 25.0 at 0.2. A preset that uses the macOS cache is being measured.

**MoEMetal trades memory for speed.** Two other settings of the same preset, on the story:

| | Speed | Peak engine memory |
|---|---:|---:|
| `LLAMA_MOE_PROTECTED_SLOTS` 77 | 16.5 tok/s | 6.4 GiB |
| `LLAMA_MOE_PROTECTED_SLOTS` 6, `LLAMA_MOE_F_NOCACHE` removed | 14.2 tok/s | 1.8 GiB |

**Faster still, but the text changes.** `LLAMA_MOE_CACHE_PRIOR` lets an expert that is already in memory replace
a missing one that scores a little higher. It is off by default. [Measurements and limits](docs/les/cache-prior.md):

| `LLAMA_MOE_CACHE_PRIOR` | Story, 65 slots | Change in log loss, 2,400 tokens of text |
|---:|---:|---:|
| 0 (default) | 15.4 tok/s | reference, 2.381 |
| 0.1 | **20.9 tok/s** (+36%) | +0.006 ± 0.009 |
| 0.2 | **22.9 tok/s** (+49%) | +0.010 ± 0.011 |

Quality was measured on a few short texts, and on 40 easy exercises that all settings solved, exact or not.

To time your own Mac, start the server and run `python3 benchmarks/chat.py --model nemochonk`.

What changed from MoEShift:

- [Chat turns](docs/les/chat-turns.md): each message resumes from the previous one with a single
  prompt split, short messages keep the expert cache warm, and a client can have the finished
  exchange read while the person reads the answer.
- [Router-guided early reads](docs/les/router-prefetch.md): the next layer's router is
  evaluated early, and its likely experts are read while the GPU works.
- [Optional cache prior](docs/les/cache-prior.md), after
  [Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099). Other Mac engines, such as
  [Slipstream](https://github.com/Schero94/slipstream), have a similar mode.
- [Expert kernels with no idle lanes](docs/les/expert-kernels.md): same bits, 1.2 ms less GPU time per token on an M3 Pro.
- The encoder no longer blocks on a layer that waits for the SSD.
- Direct SSD reads with a large protected cache, spread across layers by how much each one
  reuses its experts, and less memory wired while loading.
- Prompts are read in batches of up to 6,144 tokens, and routers stay in BF16 when that loses nothing.

[What did not help](docs/les/experiments.md) is documented too.

### Use it

You need an Apple Silicon Mac, about 80 GB of free SSD space, Python 3.10+ and Command Line Tools
(`xcode-select --install`).

```sh
git clone https://github.com/ivxnszn/moemetal.git
cd moemetal
./install.sh
```

This builds MoEMetal and installs it in your home folder, without `sudo` or Homebrew. Then:

```sh
~/.local/bin/moemetal         # the first time, choose the model: it is downloaded and prepared
~/.local/bin/moemetal-chat    # in a second Terminal window
```

The setup downloads a 40 GB file from
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), or uses the one
you already have. The model has its own license, so read it first. Settings follow the memory of
your Mac: 6 expert slots per layer below 18 GB, 65 from 18 GB and 77 from 24 GB. All of them can be changed in
`~/.config/moemetal/config.json`, see [configuration](configs/README.md).

Any client that speaks the OpenAI chat API also works, at `http://127.0.0.1:8080/v1` with the model
name `nemochonk`.

Only an M3 Pro with 18 GB has been tested. Results from other Macs, and
[contributions](CONTRIBUTING.md), are welcome.

The changes were developed with substantial help from Claude (Anthropic). The idea of
using the next router for early reads was also explored in
[boris-timofeenko/moeshift](https://github.com/boris-timofeenko/moeshift) for Qwen4.

## Other models

The Qwen4, Qwen 3.8 Flash Next and Inkling 2 Mini profiles of MoEShift are still included, but none was
tuned or tested here. For those models, look at [MoEShift](https://github.com/davide-troiani/moeshift) first: it
has a Homebrew package, a setup wizard and its own measurements.

[Configuration](configs/README.md) · [Supported models](docs/supported-architectures.md) ·
[Architecture](docs/architecture.md) · [Community benchmark](benchmarks/README.md) · [Contributing](CONTRIBUTING.md)

## Credits and license

MoEMetal is built on [MoEShift](https://github.com/davide-troiani/moeshift) by Davide Troiani, which builds on
[tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni),
[llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml).
ISTA-DASLab publishes the quantized model.

MIT license. The original Git history and copyright notices are retained, see [LICENSE](LICENSE) and the
bundled third-party licenses. Model weights have their own licenses.
