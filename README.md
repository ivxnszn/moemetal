# MoEMetal

**Chat with a 95B Mistral model on an 18 GB MacBook.**

MoEMetal runs mixture-of-experts models larger than the memory of an Apple Silicon Mac, by reading
experts from the SSD while the GPU works. It is tuned for **NemoChonk Nano 95B-A7B** (Mistral 5 Nano
Preview), a 37 GiB file on a machine with 18 GB of memory.

It is a fork of [MoEShift](https://github.com/davide-troiani/moeshift) by Davide Troiani, which did the
hard part: streaming experts from the SSD into Metal. The table compares the two on the same Mac.

| M3 Pro, 18 GB | MoEShift | MoEMetal, 18 GB preset | Change |
|---|---:|---:|---:|
| Writing 800 tokens after a [short prompt](docs/paper/data/prompts.json) | 15.5 tok/s | **19.6 tok/s** | +26% |
| The same, while another program holds 2 GiB | 13.3 tok/s | **18.0 tok/s** | +35% |
| Writing 128 tokens after a [5,984-token prompt](benchmarks/long.json) | 12.2 tok/s | **15.6 tok/s** | +28% |
| Reading that 5,984-token prompt | 20.1 s | **17.5 s** | −13% |
| Reading a 54-token prompt | 3.8 s | **3.0 s** | −22% |
| First word you see of the 4th answer in a chat, thinking capped at 40 tokens | 8.5 s | **4.8 s**, or 3.2 s [with read-ahead](docs/les/chat-turns.md) | −43%, −62% |
| Memory wired on the whole Mac at the peak, 2.4 GiB of it before the launch | **9.4 GiB** | 10.3 GiB | +0.9 GiB |

These runs were made just before the last corrections. The program with them was measured again on the first line: 19.4 against 15.3, +27% ([report](docs/paper/README.md#51-before-and-after)).

After both prompts, the two engines write **exactly the same text**. In our chat test the answers differed, because prompts are
split differently and rounding changes. The model thinks before it answers: in these tests, the 128 and 800 tokens are still its reasoning. With the preset for smaller Macs (`LLAMA_MOE_PROTECTED_SLOTS` 6 and
`LLAMA_MOE_SPARSE_FFN` 0), MoEMetal peaks at the same memory as MoEShift and writes 18.5 tok/s (+19%). In an earlier series, 46 slots
also peaked there, for 2% less speed than the preset ([table](docs/paper/README.md#54-when-other-programs-use-the-memory)).

The largest single step that keeps the text is **[lent experts](docs/les/lent-experts.md)**. The GPU reads each expert in the pages of its file instead of a copy, so
an expert no longer sits in memory twice. That alone gives +11% to +12% with the same text.

**Close your browser first.** With 4 GiB used by other programs, one trial of an earlier version was stopped by our limit on swap while the model was loading. The current
version was not tried there. If your Mac swaps, lower `LLAMA_MOE_PROTECTED_SLOTS`.

**Leave it open, and keep the memory for the rest.** The model wires about 7.5 GiB. With [two options](docs/les/pauses.md), both off by default, the model gives its memory back when no message comes, and the
conversation waits in a file on your disk. Back on a 6,129-token conversation, the first word came after 6.6 s, model loading included, instead of 23.2 s when everything is read again.

**A shorter wait for the first answer.** `moemetal-chat` loads the model while you type your first question, and [one option](docs/les/startup.md) does the same for other applications.
For a question sent 10 s after the server opened, the first word came after 3.4 s, and 8.5 s with MoEShift. For one sent at once: 6.1 and 7.4 s (one short question, 3 and 5 runs).

**Faster still, but the text changes.** `LLAMA_MOE_CACHE_PRIOR` lets an expert that is already in memory replace
a missing one that scores a little higher. It is off by default. [Measurements and limits](docs/les/cache-prior.md):

| `LLAMA_MOE_CACHE_PRIOR` | 800 tokens, 65 slots | Change in log loss, 6,994 tokens of 3 texts |
|---:|---:|---:|
| 0 (default) | 19.6 tok/s | reference |
| 0.1 | **25.6 tok/s** (+65% over MoEShift) | +0.001 ± 0.004 |
| 0.2 | **27.3 tok/s** (+76%) | +0.005 ± 0.005 |

Quality was measured on three short texts, and on 40 easy exercises that all settings solved, exact or not. On 144 harder ones, 0.1 solved 137 and exact routing 141:
a difference of −2.8 points, with an interval from −8.1 to +1.7. That neither proves a loss nor rules one out.

![Tokens per second and memory of each version](docs/paper/final.svg)

[**The report**](docs/paper/README.md) says what each change brings, where the ideas come from, how it was measured and what failed.
In short: medians of three launches on one M3 Pro (11 CPU cores, 14 GPU cores), on a charger, IQ3_S, temperature 0,
versions alternating, no browser open. The Claude app and macOS services were running, on less than one core on average. MoEShift is commit 485b8f2 with its own NemoChonk preset (context 8,192); MoEMetal has a context of 16,384. In these series, launches of the same version
differ by up to 4.2%. MoEShift released its Alpha 14 on 29 December; we did not measure it. Its changes add two other models and, from reading them, leave NemoChonk as it was on an M3. Its author reports [24.2 tok/s](https://github.com/davide-troiani/moeshift#readme) after the same long prompt on a
24 GB M4 Pro, so do not read our figures as its speed on every Mac.

**Corrections.** 31 December 2026: this page gave 0.6 s against 5.2 as the wait before the 4th answer of a chat. That was the time to read the message, before the model
starts to think. The table now gives the first word that you see. It also used to compare the memory of the two engines, 1.7 and 5.9 GiB. That counter leaves out the
weights read from files, and now the lent experts too, so it says little. The table gives the memory wired on the whole Mac instead.
30 December: earlier versions gave 13.5 and 15.6 tok/s for the first row, measured while other programs were using part of the memory.

To time your own Mac, stop the server and run `python3 benchmarks/run.py`. It starts MoEMetal itself and ends with a summary that
[you can share](benchmarks/README.md). For a chat of several messages, start the server and run `python3 benchmarks/chat.py --model nemochonk`.

What changed from MoEShift:

- [Lent experts](docs/les/lent-experts.md): the GPU reads experts in the pages of their files, one Metal buffer per expert,
  instead of copies.
- [Chat turns](docs/les/chat-turns.md): each message resumes from the previous one with a single
  prompt split, short messages keep the expert cache warm, and the server reads the finished
  exchange while the person reads the answer, whatever the chat application.
- [Router-guided early reads](docs/les/router-prefetch.md): the next layer's router is
  evaluated early, and its likely experts are read while the GPU works. [The same for prompts](docs/les/prompt-reads.md) of up to 2,560 tokens.
- [Long prompts shared with the CPU](docs/les/prompt-share.md): from 2,048 tokens on, its matrix unit computes a part of each large product, to the same bits.
  MoEShift already does this on M4 Pro; this version is for M1 to M3.
- [Optional cache prior](docs/les/cache-prior.md), after
  [Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099). Other Mac engines, such as
  [Slipstream](https://github.com/Schero94/slipstream), have a similar mode.
- [Two faster kernels](docs/les/nemochonk-kernels.md), same bits: expert products with no idle lanes, and dense layers that
  skip zero inputs. 1.2 and 0.5 ms less GPU time per token on an M3 Pro.
- The encoder no longer blocks on a layer that waits for the SSD.
- A large protected cache, spread across layers by how much each one
  reuses its experts, and less memory wired while loading.
- Routers stay in BF16 when that loses nothing.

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
using the next router for early reads is not ours: [Slipstream](https://github.com/Schero94/slipstream) does it by default, and
[boris-timofeenko/moeshift](https://github.com/boris-timofeenko/moeshift) was first to publish it for MoEShift, in answers and in prompts, with Qwen4.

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
