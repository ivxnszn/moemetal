# MoEShift, tuned for Mistral 5 Nano on an M3 Pro

This is a fork of [davide-troiani/moeshift](https://github.com/davide-troiani/moeshift).
It makes **NemoChonk Nano 95B-A7B** (Mistral 5 Nano Preview, a 37 GiB GGUF) comfortable to
chat with on a MacBook Pro with 18 GB of memory, a model twice the size of its RAM.
Everything else is upstream MoEShift, and its README follows below.

| M3 Pro, 18 GB | Upstream | This fork, 18 GB preset | Change |
|---|---:|---:|---:|
| Wait before the 4th message of a chat | 5.7 s | **0.8 s** ([with read-ahead](docs/les/chat-turns.md)), 4.2 s without | −86% |
| Writing, 800-token story | 13.5 tok/s | **15.6 tok/s** | +15% |
| Writing, in the same chat | 11.1–12.2 tok/s | **13.9–14.5 tok/s** | +18% to +29% |
| Writing, after a [5,984-token prompt](benchmarks/long.json) | 11.3 tok/s | **13.3 tok/s** | +17% |
| Peak engine memory, short prompt | **1.8 GiB** | 5.7 GiB | |

Medians of three runs on an M3 Pro (11 CPU cores, 14 GPU cores), plugged in, IQ3_S, temperature 0,
context 16,384. Upstream is commit 485b8f2 with the expert settings of its NemoChonk preset (6 protected
slots, keepalive on) and prompt batches of 2,048 tokens, not the 6,144 of that preset, so the time to
read long prompts is not compared here. The macOS file cache was emptied of the model before every run, otherwise a
repeated prompt looks faster than it is. Two identical builds differ by up to 3% from one launch
to the next. On the story and the long prompt, both engines generated identical text. In chats
the text can differ, because prompts are split differently and rounding changes.

**The fork trades memory for speed.** Two other settings of the same preset, on the story:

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

Quality was measured on two short texts only. Tests on exercises are still to come.

To time your own Mac, start the server and run `python3 benchmarks/chat.py --model nemochonk`.

What changed:

- [Chat turns](docs/les/chat-turns.md): each message resumes from the previous one with a single
  prompt split, short messages keep the expert cache warm, and a client can have the finished
  exchange read while the person reads the answer.
- [Router-guided early reads](docs/les/router-prefetch.md): the next layer's router is
  evaluated early, and its likely experts are read while the GPU works.
- [Optional cache prior](docs/les/cache-prior.md), after
  [Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099).
- The encoder no longer blocks on a layer that waits for the SSD.
- Direct SSD reads with a large protected cache, spread across layers by how much each one
  reuses its experts, and less memory wired while loading.
- Prompts are read in batches of up to 6,144 tokens, and routers stay in BF16 when that loses nothing.

[What did not help](docs/les/experiments.md) is documented too.

### Use it

You need an Apple Silicon Mac, about 80 GB of free SSD space, Command Line Tools,
CMake and Python 3.10+. There is no Homebrew package for this fork.

1. [Build from source](docs/build.md).
2. Download the IQ3_S file from
   [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
   and check its license.
3. Extract the experts with `tools/moe/experts.py`, as shown in the build guide.
4. Copy [configs/nemochonk-18gb.json](configs/nemochonk-18gb.json), set the two paths and run
   `build/bin/moeshift --config your-config.json`.

With less than 18 GB, start from [configs/nemochonk.json](configs/nemochonk.json) instead.
Only this Mac has been tested. Results from other Macs are welcome.

The changes were developed with substantial help from Claude (Anthropic). The idea of
using the next router for early reads was also explored in
[boris-timofeenko/moeshift](https://github.com/boris-timofeenko/moeshift) for Qwen4.

---

# Upstream README

**Run LLMs larger than your Mac's memory.**

MoEShift is an SSD-streaming inference engine for Apple Silicon. It loads model experts on demand, leaving more memory available for your applications.

Run Qwen4-35B-A3B GSQ-RCO IQ3_XXS at **36 tok/s** with just **3.43 GB peak RAM** on M5 Pro.

![Qwen4-35B-A3B GSQ-RCO IQ3_XXS writing a story about a self-aware coffee machine in OpenCode](assets/moeshift-opencode-demo.gif)

*Qwen4-35B-A3B GSQ-RCO IQ3_XXS in OpenCode*

## MoEShift vs. other inference engines

**MoEShift achieved the fastest prefill and decode in both tests while using under 2.9 GB of RAM.** With comparable memory use, it decoded around 3× faster than [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge). It also decoded 29–33% faster than [Splash](https://github.com/incoai/splash) while using around a quarter of its RAM.

All tests ran on the same **24 GB Apple M4 Pro** with identical Qwen4-35B-A3B GSQ-RCO IQ3_XXS GGUF files. Each percentage shows the difference relative to MoEShift for the same prompt.

| Prompt | Engine | Prefill (tok/s) | Decode (tok/s) | Peak RAM |
|---|---|---:|---:|---:|
| 83 tokens | **MoEShift** | **64.68** | **40.10** | **2.79 GB** |
| 83 tokens | BigMoeOnEdge | 20.88 (−68%) | 13.31 (−67%) | 2.74 GB (−2%) |
| 83 tokens | BigMoeOnEdge (~8 GB) | 40.02 (−38%) | 27.49 (−31%) | 7.98 GB (+186%) |
| 83 tokens | Splash | 64.20 (−0.7%) | 31.12 (−22%) | 11.17 GB (+301%) |
| 6,071 tokens | **MoEShift** | **739.42** | **37.94** | **2.89 GB** |
| 6,071 tokens | BigMoeOnEdge | 268.43 (−64%) | 13.41 (−65%) | 2.88 GB (−0.1%) |
| 6,071 tokens | BigMoeOnEdge (~8 GB) | 317.64 (−57%) | 26.47 (−30%) | 8.34 GB (+189%) |
| 6,071 tokens | Splash | 738.79 (−0.1%) | 28.55 (−25%) | 11.17 GB (+287%) |

Test conditions:

- MoEShift 0.1.0-alpha.12, BigMoeOnEdge v0.57.1 and Splash 1.8.2.
- [Short prompt](benchmarks/short.json) and full [long prompt](benchmarks/long.json). One inference per configuration and prompt, run sequentially, with 512 generated tokens, temperature 0, thinking disabled and no prompt cache hits.
- MoEShift used its existing configuration with speculative decoding disabled. BigMoeOnEdge used `--auto --cache-ceil-mb 400` or `--cache-ceil-mb 6050` with context sizes of 2,048 and 8,192 for the short and long prompts respectively, and `--ubatch 2048` for the long prompt.
- Splash used `--max-memory 11G --max-context 8192` with its DFlash2 draft. It could not start the model with Metal memory budgets of 3, 8 or 10 GiB.
- Speeds come from each engine's request timings. Peak RAM is the inference process's lifetime `phys_footprint_peak` reported by macOS `footprint -p`, in decimal GB.

## Tests and benchmarks

### NemoChonk Nano 95B-A7B GSQ-RCO IQ3_S on a 24 GB M4 Pro

| Input tokens | Decode | Prefill | Peak RAM |
|---:|---:|---:|---:|
| [5,984](benchmarks/long.json) | **24.16 tok/s** | **525.91 tok/s** | **4.20 GB** |

### Qwen4-35B-A3B on a 24 GB M5 Pro

With the model loaded, MoEShift streamed the first token in **1.33 s** and
finished a 256-token reply in **7.10 s**. The test used the IQ3_XXS model
in the demo, with no prompt cache or speculative decoding.

| Input tokens | Time to first token (TTFT) | Generation | Processing | Peak worker RAM |
|---:|---:|---:|---:|---:|
| 521–523 | **1.38 s** | **46.08 tok/s** | **1.435 tok/s** | **3.43 GB** |

Speeds and latencies are medians of three requests.

More tests are available as GitHub issues (pay attention to the runtime version; more recent 
releases offer better performance overall).

## Quick start

You'll need an Apple Silicon Mac with at least **8 GB of RAM** and
[Homebrew](https://brew.sh/).

```sh
brew install davide-troiani/moeshift/moeshift
moeshift
```

Choose a model on first launch. The first preset uses the same Qwen4
quantization as the demo. MoEShift downloads the model, prepares the files and
starts a localhost server that handles one inference request at a time.

| Setup wizard preset | Free SSD space | Model ID |
|---|---:|---|
| Qwen4-35B-A3B · GSQ-RCO IQ3_XXS | 70 GB | `qwen4-35b-a3b-rco-gsq-iq3-xxs` |
| Qwen 3.8 Flash Next (125B) | 120 GB | `qwen-3.8-flash-next-rco-gsq-iq3-xxs` |
| Inkling 2 Mini (26B) | 34 GB | `inkling-2-mini` |

In OpenCode or another OpenAI-compatible client, set the base URL to
`http://127.0.0.1:8080/v1` and select the model ID you configured.

## Configuration

To adjust memory use or conversation length, edit the JSON configuration and
restart MoEShift. [Configuration reference](configs/README.md)

All three wizard presets support SSD streaming. Other supported GGUF models can load directly
and have different memory requirements. [Supported models](docs/supported-architectures.md) ·
[Architecture](docs/architecture.md)

## Contributing

MoEShift is in alpha. If you hit a problem during setup or while using a model,
[open an issue](https://github.com/davide-troiani/moeshift/issues/new/choose).
For fixes and pull requests, see the [contributing guide](CONTRIBUTING.md).

### Share a result from your Mac

Running a Mac with less than 24 GB? Tell us which model you tried, what else
was open and how your Mac felt while it answered. Someone with the same Mac
could use that information before downloading the model.
[Run the benchmark](benchmarks/README.md) and
[share your result](https://github.com/davide-troiani/moeshift/issues/new?template=benchmark_result.yml).

## Credits and license

MoEShift builds on [tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni),
[llama.cpp](https://github.com/ggml-org/llama.cpp) and
[ggml](https://github.com/ggml-org/ggml).

ISTA-DASLab publishes the [Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
and [Flash Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
GSQ-RCO quantizations used by the wizard.

Original Git history and copyright notices are retained. See [LICENSE](LICENSE)
and the bundled third-party licenses. Model weights retain their own licenses.
