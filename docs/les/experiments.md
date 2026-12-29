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
| Cache prior with an adaptive strength, or extended to predicted experts, after [Prefetch-Steered Routing](https://arxiv.org/abs/2610.34721) | No gain at equal speed. At 0.2: 44.1 ms and KL 0.020 against 42.8 ms and 0.024 with a fixed prior. At 0.4: 42.1 ms and 0.050 against 38.5 ms and 0.083 (one run each) |
| Draft several tokens at once | Not built: this GGUF has no draft layers. A replay of recorded routes needs 1.7 times as many experts for two tokens, and twice the reads |

## Measuring small gains

Comparing the tokens of two launches pairwise gives a narrow interval that means little: two
launches of the same binary differed by 2 ms per token (3%), with an apparent error of 0.2 ms.
Treat the launch as the sample and alternate the versions, or switch the option every few tokens
within one launch. Empty the file cache before each launch, for the model files only, with
`msync(MS_INVALIDATE)` on a shared mapping.
