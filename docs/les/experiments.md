# Experiments that were not kept

Measured with NemoChonk Nano IQ3_S on an M3 Pro with 18 GB. They may turn out differently on
a Mac with more memory or a faster SSD.

| Idea | Result |
|---|---|
| Predict two expert layers ahead | Slower: less accurate, and the extra router costs GPU time |
| Correct the prediction halfway through the layer | No gain in two runs, and a simulator put the limit near 1% |
| Second-level expert cache in purgeable memory | No gain at 18 GB: macOS discarded about two thirds of it. The simulator expected 27% fewer reads with 2 GB that stay in memory |
| GPU spinning on shared memory instead of waiting for a `MTLSharedEvent` | −0.7 ± 0.6 ms per token, about 1%, for an undocumented Metal feature |
| Publish the router before the prediction for the next layer | +1.0 ± 2.1 ms per token over 7 launches each |
| Metal IO instead of `pread` | Same speed or slower |
| Run the two routers of a layer side by side on the GPU, without false barriers between adjacent buffers | −0.3 ± 0.5 ms per token over 7 alternated launches each, with experts in memory: not shown to help |
| Cache prior with an adaptive strength, or extended to predicted experts, after [Prefetch-Steered Routing](https://arxiv.org/abs/2610.34721) | No gain at equal speed. At 0.2: 44.1 ms and KL 0.020 against 42.8 ms and 0.023 with a fixed prior. At 0.4: 42.1 ms and 0.050 against 38.5 ms and 0.083 (one run each) |
| Another eviction rule for the protected cache, same text | Replay of 2,394 recorded tokens: 63.9 reads per token now, 63.0 with the best of 24 other rules, 37.0 for an ideal cache that knows the future |
| Drop a missing expert instead of replacing it, with a prior of 0.1 | Worse text: KL +0.0030 ± 0.0012 over 1,400 tokens. Halving the weight of the replacement changes nothing measurable |
| Read the replaced expert in the background for the next token, with a prior of 0.2 | KL 0.0167 instead of 0.0218, but 60 ms per token instead of 44 (one launch each): these reads delay the urgent ones |
| Prior of 0.1 on as many experts as the layer has slots, instead of as many as it has protected slots | KL −0.0002 ± 0.0003 over 4,400 tokens of two texts: not shown to help |
| Prior set per layer from a measured sensitivity (the first four and last eight expert layers tolerate it 2 to 3 times better) | KL −0.0004 ± 0.0005 on the same tokens: not shown to help |
| Correct the early prediction by the mean error of each expert, an idea close to [Speculating Experts](https://arxiv.org/abs/2603.19289) | 6.4 of 10 experts right instead of 6.2 and 6.3, on two texts not used for tuning: almost nothing |
| Read ahead the experts whose calibrated probability is high, instead of always the first five | Replay of the same two texts: about 2 more useful reads per token (1.7 and 2.4) out of 63 to 69 missing experts, at about equal reads. Not built: going from four to six experts read ahead gave about 8 more useful reads and no visible speed gain |
| Rank all 262,144 words roughly with a smaller matrix, then compute only the best candidates exactly, as in [SVD-softmax](https://proceedings.neurips.cc/paper/2017/hash/4e2a6330465c8ffcaa696a5a16639176-Abstract.html) | Replay of 400 tokens per text, matrix fitted on the other texts. With 512 dimensions and 2,048 candidates: 1 best word lost on the documentation text, 0 on the French one. The text would no longer be guaranteed |
| Keep only the 40 best words before the sampling chain, at a temperature above 0 | Same word 400 times out of 400, but 0.09 ms per token saved. Not worth the code |
| Guess the experts of the first expert layer from the word, before the GPU starts: its last experts, or its embedding passed through the router for a new word | −0.8 ± 1.1 ms per token with 3 reads and −0.4 ± 1.1 with 5, over 792 comparisons each on two texts (two standard errors). About 2 of the 3 reads were useful and the layer waited 1.0 ms less, but the gain on the whole token was not above the noise |
| Read each expert in 16 parts instead of 4 with a hint to macOS, when several are missing | 10% to 12% faster for 2 to 4 experts read on their own, but **+6.2 ± 0.7 ms per token** in the engine, over 2,076 tokens of three texts. A gain on isolated reads says little about the engine |
| Treat urgent reads and early reads differently | Nothing better than now, over 970 tokens of two texts: urgent reads in 16 parts +5.2 ± 1.6 ms per token, early reads in 16 parts +2.3 ± 1.6, early reads at a low disk priority +3.0 ± 2.1, early reads in one part +1.1 ± 2.1 |
| Bring in the pages of a lent expert before taking the lock of its layer | +0.9 ± 0.2 ms per token for early reads only and +1.8 ± 0.3 for all reads, over 882 tokens of two texts. Touching each page costs more than the wait it avoids. [Lent experts](lent-experts.md) |
| Read the real experts of a layer during its own attention, in prompts | −1.5% at 1,000 tokens, −0.3% at 500, +0.3% at 200, one launch each. [Early reads](prompt-reads.md) already fill that time |
| Lend experts in prompts too, instead of copying them | Not built. On its own, with 270 experts of a layer in memory: 29 ms to copy, 9 ms to lend. With experts to read as well: 33 ms against 39 when 17% are missing, 74 against 73 at 44%, 155 against 136 at 89% |
| Share a prompt with the CPU under 2,048 tokens | 3.7% longer at 1,030 tokens and 2.6% at 1,500, two texts: the SSD limits there, not the GPU. [From 2,048 tokens on](prompt-share.md), it helps |
| Drop the pages read early for a prompt also when no answer came before it | A 50-token first message took 2.80 s instead of 2.53 (one launch each): with free memory left, keeping them is better |
| Lossless compression of the expert files | Not built. Order-0 entropy of each byte position of the blocks, 24 experts in each of 6 layers: 96.6% of the size on average, 92.8% in the best matrix |
| Store experts by column to skip zero inputs | 42% faster on its own, but experts are stored by row in their files. [Details](nemochonk-kernels.md#next) |
| Draft several tokens at once | Not built: this GGUF has no draft layers. A replay of recorded routes needs 1.7 times as many experts for two tokens, and twice the reads. [Slipstream](https://github.com/Schero94/slipstream/blob/main/BENCHMARKS.md) measured drafts on an M3 Pro with 36 GB and another model: once experts are read ahead, as they are here, drafts make writing 8% slower with a 4 GiB cache (9.23 tokens/s instead of 10.04) and 13% slower with 10 GiB (15.21 instead of 17.52) |

## Measuring small gains

What works best here: replay the same text once per version, and rotate the versions at every token. Each token is then measured in every
version with the same experts to read, and each version runs in every launch, so both effects cancel out. The two read tests above were done this way.
Their errors are twice the standard error between groups of consecutive tokens. macOS was analysing photos in the background during part of these runs.

Comparing the tokens of two launches pairwise gives a narrow interval that means little: two
launches of the same binary differed by 2 ms per token (3%), with an apparent error of 0.2 ms.
Treat the launch as the sample and alternate the versions, or switch the option every few tokens
within one launch. Empty the file cache before each launch, for the model files only, with
`msync(MS_INVALIDATE)` on a shared mapping.

Two blind spots of these methods cost us a day. Versions that rotate at every token share one file cache, so what one version evicts slows the others too:
use whole launches for anything that changes what stays in memory. And with a file cache emptied before each launch, nothing shows what happens at the second
message of a chat, where the cache is full: [early reads in prompts](prompt-reads.md#in-a-chat) looked good until we measured that.
