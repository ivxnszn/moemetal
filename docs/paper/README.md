# Running a 95B mixture-of-experts model on an 18 GB Mac: what each change brings

*Technical report of the MoEMetal project, 31 December 2026. Every number here was measured on one Mac. Speeds and quality can be
recomputed from [the data](data) with [figures.py](figures.py); GPU times come from [the notes on the kernels](../les/nemochonk-kernels.md).
It has not been peer reviewed. Second version: it adds change 10 (section 5.3) and measures the main results again with it. It also corrects the first one:
the versions with 6 slots ran without change 9, which the text did not say, and the memory of the engine alone left out most of the weights.*

**Summary.** We start from MoEShift, on an M3 Pro with 18 GB. On a quiet Mac and with the same text to the last character, MoEMetal
writes 20.1 tokens per second instead of 16.0 (+26%), and 18.1 instead of 13.6 (+33%) when another program holds 2 GiB. An optional bonus for experts
that are already in memory reaches 25.4 (+58%) or 27.3 (+70%), but the text changes; section 5.7 measures by how much. In a chat, the fourth
answer starts after 2.6 s instead of 5.2, or 0.6 s if the client reads ahead. The ideas are mostly known, and section 2 says where they come
from. What this report adds is a cache that lends each
expert to the GPU from the pages of its file instead of copying it (+12%), two GPU kernels that keep every bit, the cost of each change on one machine, and the attempts that failed.

## 1. The problem

NemoChonk Nano 95B-A7B has 95 billion parameters but uses about 7 billion for each token. Its GGUF file takes
37 GiB in IQ3_S, twice the memory of the Mac used here. Most of it is experts: 28 layers with 512
experts each, of which a router picks 10 per token. One expert weighs about 2.4 MiB.

[MoEShift](https://github.com/davide-troiani/moeshift), by Davide Troiani, already solved the hard part: it keeps
the experts on the SSD, copies the ones a token needs into Metal buffers, and keeps the most requested ones
in memory. MoEMetal is a fork of it (commit `485b8f2`). This report asks a narrow question: **starting from there,
which changes make a difference, by how much, and at what cost?**

## 2. Existing work

None of the main ideas below is ours. This is where they come from, and what is close to this project.

| Work | What it does | Relation to MoEMetal |
|---|---|---|
| [MoEShift](https://github.com/davide-troiani/moeshift) | Streams experts from the SSD into Metal, with a protected cache | The code we start from, and the "before" of every comparison |
| [Slipstream](https://github.com/Schero94/slipstream) | llama.cpp fork for Macs. Reads experts ahead with the next router (exact), and an opt-in Turbo mode favors experts in memory (changes the text) | The closest work. It had both ideas before us, in another engine and for other models |
| [Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099), Skliar et al., 2024 | Adds a bonus to experts that are in memory, without training | Source of our cache prior |
| [Prefetch-Steered Routing](https://arxiv.org/abs/2610.34721), Huang, 2026 | Makes that bonus independent of transfer timing, and extends it to predicted experts | Same reproducibility rule. We tried its extension (section 6) |
| [CECAR](https://arxiv.org/abs/2611.20119), Kim et al., 2026 | Joint routing and cache policy | Not implemented |
| [Expert Sniper](https://github.com/walter-grace/expert-sniper), [expertstream](https://github.com/arancool3000/expertstream) | Other Mac engines with a routing bias, or that skip light missing experts | Same family of approximations |
| [Fast Inference of Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238), [FlashMoE](https://arxiv.org/abs/2601.17063), [SpecMD](https://arxiv.org/abs/2602.03921) | Early reads and cache policies on other hardware | Background |
| [boris-timofeenko/moeshift](https://github.com/boris-timofeenko/moeshift) | Router-guided early reads in MoEShift, for Qwen4 | Same idea on another model, found in the same code base |
| [ReLU Strikes Back](https://arxiv.org/abs/2310.04564), Mirzadeh et al., 2023; [2:4 activation sparsity](https://arxiv.org/abs/2503.16672), Haziza et al., 2025 | Use the zeros that ReLU and squared ReLU leave, to skip weights | Same idea as our change 9 |
| [moeflux](https://docs.rs/crate/moeflux/latest/source/src/riir/io/expert_io.rs) | Lends file pages to Metal through a residency set, one buffer for the whole file of a layer | The closest to our change 10, which lends experts one by one and evicts them. A cache of single experts is out of its scope |
| [ds4, issue 638](https://github.com/antirez/ds4/issues/638) | Reports that a large view of a file is wired whole: 8 to 10 GiB more for 2 GiB used | The reason to have one buffer per expert |
| llama.cpp [28086](https://github.com/ggml-org/llama.cpp/pull/28086) and [28692](https://github.com/ggml-org/llama.cpp/pull/28692), masterFoad, 2026 | Metal kernels that share narrow IQ rows between lanes, for widths that divide 1,024 | Same problem as our change 8, which handles the 768-weight rows they leave out |

**No direct comparison with Slipstream.** When this was written, its documentation listed neither NemoChonk nor the
IQ quantizations among what it supports, so the two engines cannot run the same file. On its own test model,
Slipstream reports [+32% from early reads and +86% with Turbo](https://github.com/Schero94/slipstream#lookahead-prefetch-and-turbo-v040)
with a 4 GiB cache. Those figures come from another model and another Mac: they do not rank the engines.

## 3. What changed, exactly

| # | Change from MoEShift | Text | Where |
|---|---|---|---|
| 1 | The encoder keeps polling the router instead of blocking on a layer that waits for the SSD | same | `ggml-metal-context.m` |
| 2 | Routers stay in BF16 when their F32 values lose nothing | same | `llama-model-loader.cpp` |
| 3 | Large protected cache (65 slots per layer instead of 6), spread across layers by how much each one reuses its experts | same | `llama-moe-protected-cache.h`, `llama-moe-tensor-loader.cpp` |
| 4 | Option to read the SSD directly, without the macOS file cache | same | `llama-moe-slot.cpp` |
| 5 | The router of the next expert layer runs early, and its likely experts are read while the GPU works | same | `nemochonk.cpp`, `llama-moe-slot.cpp` |
| 6 | Chat turns: one prompt split, resumed at the next message; short messages keep the cache warm; a client can have the finished exchange read in advance | can differ | `server-context.cpp` |
| 7 | Optional cache prior for NemoChonk, off by default | **changes** | `llama-moe-slot.cpp`, `llama-graph.cpp` |
| 8 | Expert kernels with no idle lanes for rows of 768 weights | same | `ggml-metal.metal`, `ggml-metal-device.cpp` |
| 9 | The 4 dense layers skip the weights that a zero input would multiply, for 153 MiB more memory | same | `ggml-metal.metal`, `ggml-metal-device.m`, `ggml-metal-ops.cpp` |
| 10 | Experts are lent to the GPU from the pages of their file, one buffer each, instead of copied into slots | same | `bridge-cpu.mm`, `ggml-metal.metal`, `llama-moe-slot.cpp` |

Changes 1, 2, 3 (the split across layers) and 6 are engineering on this code base. Change 8 is a new layout for a known
problem. Changes 4, 5, 7 and 9 apply known ideas to this model.
Change 10 uses known building blocks (`newBufferWithBytesNoCopy`, residency sets). We did not find them used for a cache of single experts, but we only read
two projects closely on this point, so we do not claim to be the first. What we add to 7 is a rule and a measurement:

- **The rule.** The bonus goes to the most requested experts of a layer, as many as it has protected slots, and never
  looks at which reads have finished. The text therefore does not depend on the speed of the SSD. Prompts are
  read exactly.
- **The measurement.** `forced-decode` records what the model predicts for each token of a fixed text, with and
  without the bonus, so anyone can check the cost on their own texts.

More detail: [early reads](../les/router-prefetch.md), [cache prior](../les/cache-prior.md),
[chat turns](../les/chat-turns.md), [kernels](../les/nemochonk-kernels.md),
[lent experts](../les/lent-experts.md).

## 4. Method

**Machine.** One MacBook Pro M3 Pro, 11 CPU cores, 14 GPU cores, 18 GB, macOS 27.3. Model
[NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF).

**Speed.** One launch is one sample: tokens inside a launch are not independent, and on a quiet Mac two launches of the same program
usually differ by up to 3%. Versions alternate, one engine at a time, temperature 0.
MoEShift runs with the settings of its own NemoChonk preset (context 8,192, 8 threads), MoEMetal with those of its 18 GB preset (context 16,384, 5 threads).
Both read prompts in batches of 6,144 tokens. Before each launch
the model is removed from the macOS file cache, otherwise a repeated prompt looks faster than it is. We give the
median and the range.

**Memory in use.** What other programs leave free decides how much of the model macOS can cache, so it changes the
result. Speeds are given on a quiet Mac: no browser and no other large program open, with the limit on their load given below. A separate series
repeats three versions while a program holds 2 GiB.

**Memory.** Tables give the memory wired on the whole Mac at its peak, sampled about every second once the model is loaded: about 2.4 GiB of it is there before the launch. The engine alone, as
Activity Monitor shows it, leaves out the pages of files: the dense weights, and the lent experts of change 10. It is in `speed.csv`, for comparison between versions that copy.

**Computation alone.** For the kernels, expert reads are turned off and the two versions alternate at every token of the same
launch. This removes the SSD and the differences between launches.

**Rejected launches.** A launch starts after 30 s of quiet, and is done again if other programs used more than 1.5 CPU cores
on average while it ran, or if a safety limit on swap or heat stopped it. This rule was set before the final series, and is the same
for every version. On 31 December we lowered the limit to one core before the series started, because macOS was analysing photos in the background. Six launches
were done again in the series of section 5.2. The series of 31 December (5.1 and 5.3 to 5.6) all use the lower limit, and no launch was rejected. A first try of the first series of section 5.3 is not in the data: macOS was analysing
photos, four launches were rejected, and the limit on swap then stopped it.

**GPU clock.** macOS lowers the clock of the GPU in some runs. `speed.csv` gives, for each launch, the share of time at the highest clock, and how many
3-second samples spent more than 30% of their time at the lowest one. In 7 of the 216 launches this number is not zero: the slowest launch with direct reads in section 5.2, and
all six launches of the `memory` series with 30 or 46 slots, exact text and direct reads. A GPU that often waits for the SSD is a likely
reason; we did not prove it. We kept these launches, because no rule set beforehand excluded them. None is in the final series.
A first try of the chat and the long prompt, on 30 December, is not in the data. It ran on a 20 W charger with the battery at 6–8%. The GPU ran at its highest clock for
only 2–23% of the time after the first minutes, and both engines fell to 5.4–7.5 tokens/s. We did both again on a 70 W charger, with a new rule for both engines: a launch is
rejected if the GPU spends time at its lowest clock. No launch was rejected for this reason.

**Same text.** For changes said to keep the text, the SHA-256 of the answers must be equal.

**Quality of the cache prior.** The model reads a fixed text one token at a time, exactly and then with the prior.
We compare the log loss on the text (lower is better), and the Kullback-Leibler divergence (KL) between the two
predictions, on the 256 most likely tokens. The error is twice the standard error over blocks of 25 tokens.

## 5. Results

### 5.1 Before and after

| Version | Tokens/s | Range | Change | Read from SSD | Wired on the Mac | Same text |
|---|---:|---:|---:|---:|---:|---|
| MoEShift, its own settings | 16.0 | 15.6–16.1 | | 83 GiB | 9.3 GiB | yes |
| MoEMetal, 6 slots, copied | 17.7 | 17.7–18.2 | +11% | 87 GiB | 9.3 GiB | yes |
| MoEMetal, 6 slots (preset below 18 GB) | 18.7 | 18.6–18.9 | +17% | 88 GiB | 9.3 GiB | yes |
| MoEMetal, 65 slots, copied | 18.0 | 17.9–18.3 | +13% | 97 GiB | 10.4 GiB | yes |
| **MoEMetal, 65 slots (preset)** | **20.1** | 20.0–20.3 | **+26%** | 81 GiB | 10.4 GiB | yes |
| 65 slots, cache prior 0.1 | 25.4 | 25.3–25.6 | +58% | 41 GiB | 10.3 GiB | no |
| 65 slots, cache prior 0.2 | 27.3 | 27.3–27.3 | +70% | 29 GiB | 10.4 GiB | no |

800 tokens of a story, 3 launches each, on a quiet Mac, on a charger. All changes included, except change 9 with 6 slots, and change 10 where it says *copied*.
The slowest exact launch of MoEMetal is faster than the fastest of MoEShift.

**The large cache only pays with lent experts.** With copies, 6 and 65 slots are within the noise: what a large cache holds, the macOS file cache holds too, so part of the memory
is used twice. Without copies, 65 slots are 8% faster than 6.

The first version of this report gave 16.4 for MoEShift and 18.2 for MoEMetal with copies, on battery. Those launches are in the data as `final`.

![Tokens per second and memory of each version](final.svg)

### 5.2 One change at a time

This series was measured before changes 8, 9 and 10, and with direct SSD reads (change 4), which the preset used at the time.

| Version | Tokens/s | Range | Read from SSD | Engine alone | Same text |
|---|---:|---:|---:|---:|---|
| MoEShift, its own settings | 15.7 | 14.1–16.7 | 90 GiB | 1.7 GiB | yes |
| MoEShift, 65 protected slots | 14.8 | 13.2–15.8 | 97 GiB | 5.5 GiB | yes |
| MoEMetal, same settings | 16.1 | 14.8–16.7 | 96 GiB | 5.6 GiB | yes |
| + direct SSD reads | 14.7 | 11.5–14.8 | 121 GiB | 5.6 GiB | yes |
| + early reads | 16.1 | 15.4–16.1 | 128 GiB | 5.6 GiB | yes |
| + cache prior 0.1 | 22.7 | 21.3–22.8 | 64 GiB | 5.6 GiB | no |
| cache prior 0.2 instead | 25.0 | 23.4–25.2 | 45 GiB | 5.5 GiB | no |

5 launches each. The ranges of the exact versions overlap: this series shows the effect of the prior, and only hints at the others.

![Tokens per second after each change](ablation.svg)

Three things to read in it:

- **More memory does not help MoEShift by itself.** With 65 slots it is no faster than with 6. The likely reason is that macOS was already keeping the same experts in
  free memory.
- **Direct reads were a mistake on a quiet Mac.** They give up that free memory. Early reads then only win back what was lost. A second series, on
  the same night, compared both: 17.3 tokens/s through the macOS cache (17.2–18.0), 16.3 with direct reads (16.0–16.4), 15.4 for MoEShift (15.2–16.4), 4 launches each. The preset now goes through the macOS cache.
- **The cache prior brings the most**, because it halves the bytes read, or better. It is also the only change that touches the text.

Changes 8 and 9 are too small to show between launches, which differ by up to 3%. Measured token by token inside one launch, change 8
saves 1.22 ± 0.11 ms per token (3.5% of the GPU time) and change 9 saves 0.51 ± 0.09 ms (1.6%), with two standard errors. For each, 450 tokens of three texts
gave the same 256 best words and the same probabilities, byte for byte ([details](../les/nemochonk-kernels.md)).

### 5.3 One copy instead of two

With change 10, a slot no longer holds a copy of its expert: it holds the address of the expert in the pages of its file, which a residency set keeps in memory.
[How it works](../les/lent-experts.md). Same program, one setting changed, 3 launches each:

| Series | Copied | Lent | Change | Read from SSD |
|---|---:|---:|---:|---:|
| First version, quiet Mac | 18.0 (17.9–18.3) | 18.5 (18.4–18.5) | +2.9% | 97 → 82 GiB |
| Final version, quiet Mac | 17.9 (17.8–17.9) | 19.9 (19.9–20.0) | **+11%** | 98 → 83 GiB |
| Final version, 2 GiB in use | 16.4 (16.3–16.6) | 18.1 (18.1–18.1) | **+11%** | 113 → 98 GiB |

We had decided beforehand to make it the default only if it was more than 3% faster with the same text, on a quiet Mac and then with 2 GiB in use. The first version failed.
It read 15% less, but two mistakes in our code wasted most of the gain. A safety check waited for a lock that is held while an expert comes from the SSD, and evicted
experts were taken out before the GPU was told to go on, not after. Measured token by token, each token in every version, fixing both saves
6.1 ± 0.8 ms per token out of 63.0 (882 tokens of two texts). We then ran a new series with the same rule, and the first one stays in the table.

The text is the same: for 1,200 tokens of three texts, the loss and the 256 best words with their probabilities are equal byte for byte.

**It is not a saving of memory.** The Mac has 10.3 to 10.5 GiB wired at the peak in both versions. What changes is what the rest of the memory holds: other experts, instead of a second copy of the same ones.

### 5.4 When other programs use the memory

A program holds 2 GiB of random data and reads it again every 2 seconds. 3 launches each, all changes included except change 9 with 6 slots, same text:

| Version | Tokens/s | Range | Change | Read from SSD | Wired on the Mac |
|---|---:|---:|---:|---:|---:|
| MoEShift, its own settings | 13.6 | 13.4–13.7 |  | 110 GiB | 9.5 GiB |
| MoEMetal, 6 slots | 16.7 | 16.6–16.8 | +23% | 113 GiB | 9.3 GiB |
| MoEMetal, 65 slots | 18.1 | 18.0–18.3 | +33% | 99 GiB | 10.4 GiB |

The advantage over MoEShift is larger than on a quiet Mac: against section 5.1, measured an hour earlier, MoEShift loses 15% and our preset 10%. 6 slots are 8% slower than 65. More than 2 GiB in use was not measured.

Two earlier choices were made in these conditions, before change 10. The macOS file cache replaced direct reads because it was at most 3% slower, as decided beforehand:
16.4 tokens/s against 16.6. And 65 slots stayed in the preset because 6 slots lost more than 3%: 15.6 against 16.6. These series are in the data too.

### 5.5 Waiting in a chat

Four messages, answers of up to 150 tokens, seconds before the first token. Medians of 3 runs, all changes included:

| Message | MoEShift | MoEMetal | MoEMetal, read-ahead |
|---|---:|---:|---:|
| 1 | 3.79 s | 3.80 s | 3.81 s |
| 2 | 3.72 s | 3.48 s | 0.93 s |
| 3 | 4.64 s | 3.29 s | 0.66 s |
| 4 | 5.15 s | 2.56 s | 0.63 s |

![Seconds before the first token at each message](chat.svg)

Each answer has to be read again without its reasoning before the next one. With *read-ahead*, the client asks for it while the person is
reading. The work is the same, but nobody waits for it. A client that does not ask for it gets the middle column,
which gains nothing on the first message and little on the second.

The answers themselves are written at 16.7 to 17.6 tokens/s without read-ahead (median of each message), against 12.5 to 14.5 for MoEShift.

The three columns do not write the same answers, because MoEMetal cuts prompts in one place instead of three and the rounding differs. In the same
program, turning this single cut on or off is enough to change the first answer. Each version repeats its own answers exactly in the 3 runs.
Two earlier series gave 5.0, 3.2 and 0.8 s for the fourth message before changes 8 and 9, and 5.2, 3.4 and 0.8 s before change 10.

### 5.6 After a long prompt

A prompt of 5,984 tokens, then 128 tokens of text. Medians of 3 runs, all changes included, same text:

| Engine | Tokens/s | Range | First token |
|---|---:|---:|---:|
| MoEShift | 12.2 | 12.2–12.2 | 20.2 s |
| MoEMetal | 15.4 | 15.1–15.5 | 20.1 s |

+27% while writing, and the slowest launch of MoEMetal is faster than the fastest of MoEShift. Reading the prompt takes the same time.
Before change 10, two series gave +13% (12.6 and 14.3 tokens/s) and +14% (12.2 and 13.9).

### 5.7 What the cache prior costs

Change in log loss, plus or minus twice the standard error:

| Prior | Technical English, 2,400 tokens | French, 2,400 tokens | Python code, 2,194 tokens |
|---:|---:|---:|---:|
| 0, exact | reference, 2.381 | reference, 0.470 | reference, 0.419 |
| 0.05 | +0.001 ± 0.006 | −0.002 ± 0.005 | +0.001 ± 0.007 |
| 0.1 | +0.006 ± 0.009 | −0.003 ± 0.004 | −0.002 ± 0.006 |
| 0.2 | +0.010 ± 0.011 | +0.002 ± 0.006 | +0.001 ± 0.009 |
| 0.3 | +0.022 ± 0.018 | +0.011 ± 0.009 | +0.010 ± 0.012 |

![Speed and change in log loss for each value of the prior](prior.svg)

Up to 0.2, no text shows a loss above twice its standard error. At 0.3, two of the three do. Over the 6,994 tokens together, the loss
changes by +0.001 ± 0.004 at 0.1, by +0.005 ± 0.005 at 0.2 and by +0.015 ± 0.008 at 0.3. This test can miss a small loss: it rules out
one of more than about 1% in perplexity at 0.2.

On 40 easy exercises, exact routing, 0.1 and 0.2 each gave 40 correct answers. That rules out a collapse, nothing finer.

## 6. What did not help

These are negative results on this Mac and this model. Quality differences are in KL against exact routing, on tokens read
one at a time; lower is better.

| Idea | What we expected | What happened |
|---|---|---|
| Better rule to evict experts, same text | Fewer reads | Replay of 2,394 recorded tokens: 63.9 reads per token with our rule, 63.0 with the best of 24 other rules. An ideal cache that knows the future needs 37.0, so what is left is in prediction, not in the rule |
| Drop a missing expert instead of replacing it with one in memory | Less noise in the sum | Worse: KL +0.0030 ± 0.0012 over 1,400 tokens of two texts. Giving the replacement half its weight: −0.0004 ± 0.0009 over 700 tokens, no visible effect |
| Read the replaced expert anyway, in the background, for the next token | Better text at the same speed | Better text, much slower: with a prior of 0.2, KL 0.0167 instead of 0.0218, but 60 ms per token instead of 44 (one launch each). These reads compete with the urgent ones |
| Count the votes of the experts the router wanted, not those it got | Less drift | Replay: more reads at equal distortion, because the favored experts are no longer the ones in memory |
| Favor as many experts as the layer has slots, not only as many as it has protected slots | Replay of one text: 11% less displaced weight at equal reads | KL −0.0002 ± 0.0003 over 4,400 tokens of two texts not used for tuning: not shown to help |
| Stronger bonus in the layers that tolerate it | 11% lower KL at equal reads | On two texts, the first four and the last eight expert layers are 2 to 3 times less sensitive than the middle ones. But a bonus set per layer from this gave −0.0004 ± 0.0005 on the same two unseen texts: not shown to help |
| Extend the bonus to predicted experts ([Prefetch-Steered Routing](https://arxiv.org/abs/2610.34721)) | Better trade-off | No gain at equal speed on this Mac |
| Read the SSD directly, without the macOS file cache | No double copy in memory | Slower on a quiet Mac: 16.3 tokens/s against 17.3 through the cache, 4 launches each. macOS uses free memory as a second cache |
| Lookup tables in half precision and signs applied with XOR in the expert kernels | Less work per weight | 11% to 56% slower, depending on the variant |
| Rank the 262,144 words roughly with a smaller matrix, then compute only the best candidates exactly (as in [SVD-softmax](https://proceedings.neurips.cc/paper/2017/hash/4e2a6330465c8ffcaa696a5a16639176-Abstract.html), Shim et al., 2017) | Less work in the output layer, 3.3 ms per token | Does not keep the text: with 512 dimensions and 2,048 candidates, 1 word out of 400 was lost on the documentation text (0 on the French one). A safety margin that catches the losses would accept only 39% of the tokens of that text |
| Guess the experts of the first expert layer from the word alone, before the GPU starts, by remembering which experts the same word used last time | 1 to 1.5 ms less per token | −0.8 ± 1.1 ms over 792 comparisons on two texts, below the rule set beforehand (more than two standard errors). The first expert layer waits about 1 ms less, but the whole token does not show it |
| Read each expert in 16 parts instead of 4 when several are missing | Shorter waits: 10% to 12% faster for 2 to 4 experts read on their own | 6.2 ± 0.7 ms more per token in the engine, over 2,076 tokens of three texts. Changing only the early reads, or their disk priority, did not help either |
| Bring in the pages of an expert before taking the lock that protects its layer (change 10) | Less waiting between reads | 0.9 ± 0.2 ms more per token for early reads only, 1.8 ± 0.3 ms for all reads, over 882 tokens of two texts |
| Compress the expert files without loss | Fewer bytes to read | Not built: the entropy of each byte of the blocks, over 6 layers, is 96.6% of its size, so 3.4% fewer bytes at best, before the cost of decoding |
| Fewer exchanges between CPU and GPU | Less waiting | 0.13 ms less per token at best, out of 36 |
| Run the two routers of a layer side by side on the GPU | Shorter GPU time | −0.3 ± 0.5 ms per token over 7 launches each: not shown to help |

For the two rules that change how the bonus is spread, we decided before measuring to keep one only if it lowered the KL
by more than twice the standard error, at no cost in speed. Neither did, so the engine keeps the simpler rule. The gains
expected were about as large as the error, so these tests do not rule out a small one.

[The full list](../les/experiments.md) has the other attempts.

## 7. Limits

- **One Mac, one model, one quantization.** The balance between GPU and SSD differs on every Mac.
- **Comparison with MoEShift only.** Nothing here ranks MoEMetal against Slipstream or other engines.
- **Few texts.** The quality tests cover three texts, 6,994 tokens in all, and 40 easy exercises. The French text was written by the model itself, so it is easy
  to predict and hides small losses.
- **A small loss on a text is not a guarantee.** The prior can still change an answer to a hard question. It only acts
  while writing, so tests that only score a prompt would show no loss by construction.
- **Memory.** The 18 GB preset wires about 1.1 GiB more than MoEShift. The preset with 6 slots wires as much as MoEShift, for +17%.
- **macOS 15 or later** is needed for change 10. Before that, the engine copies experts as before. We could not test it on an older system.
- **Power.** The Mac was on battery or on a 20 W charger for part of the older runs. Versions alternate, so all of them were
  measured in the same conditions, and `speed.csv` gives the state of the battery for each launch.
- **Zeros left unused.** 85% to 87% of the inputs of the second expert product are exactly zero. The files store weights by row,
  so these products are still computed. Only the 4 dense layers use their zeros.

## 8. Do it again

```sh
./install.sh                          # the program, then `moemetal` to get the model
scripts/check.sh                      # all the checks that need no model
python3 benchmarks/chat.py            # times a running server
python3 docs/paper/figures.py         # redraws the figures from the data
```

[Measuring the cache prior](../les/cache-prior.md#measuring-it-yourself) gives the commands for quality. The English text is
`docs/architecture.md` at commit `ff3db5b`, and the code is `tools/moe/experts.py`. The French text is
[data/french.txt](data/french.txt), and the story prompt is in [data/prompts.json](data/prompts.json).

| File | One row is |
|---|---|
| [data/speed.csv](data/speed.csv) | one launch: settings, speed, wait, bytes read, peak memory, GPU clock, hash of the text |
| [data/chat.csv](data/chat.csv) | one message of one conversation |
| [data/quality.csv](data/quality.csv) | one reading of a text, compared with exact routing |

This work was done with substantial help from Claude (Anthropic), which wrote most of the code and ran the measurements
under the direction of the author.
