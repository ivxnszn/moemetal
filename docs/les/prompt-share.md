# Long prompts: the GPU and the CPU compute together

To read a long prompt, the engine mostly multiplies large matrices. On this Mac, the GPU does about 2.0 trillion multiplications per second
on them, and the matrix unit of the CPU, which Apple opens through Accelerate, 0.55 to 0.66 trillion. The CPU was idle. Together they reach 2.7: the GPU does not
slow down when both work.

From 2,048 tokens, the CPU now takes a part of each large product while the GPU computes the rest:

- **Dense projections**: the last columns of the result.
- **Experts**: the ones with the most tokens. With 512 to 1,024 tokens, 7 to 9 experts out of 512 already do 22% of the work, so the CPU has few weights to decode.

The share adjusts itself: after each product, it moves towards the one with which both sides would have ended together. It settles around a fifth.

## Same text, to the last bit

The kernels of the GPU round weights and inputs to half precision, then add the products one by one with a fused multiply-add. The CPU does the
same here, so it does not matter where a product is cut. Three things had to be right:

- **The order of the additions in Accelerate.** Apple does not document it. Over 4,560 shapes on an M3 Pro, `cblas_sgemm` added in the same order as the GPU from
  2 rows and 32 columns. With a single row, it calls another routine and the last bits differ. The engine never sends it fewer than 32 rows and 64 columns. At
  startup it checks a product of 32 rows and 64 columns at five lengths, from 768 to 12,288, and turns sharing off if the order is not the expected one.
- **Q4_K.** The kernel of llama.cpp divides the scale of each block by 16 in half precision, which drops bits of the smallest scales. The CPU does it too:
  both sides must multiply the same weights, even slightly rounded ones.
- **Single rows.** Our first version was wrong in 4 blocks out of 148 million values: experts with 1,025 or 2,049 tokens left one row alone.

`test-metal-moe-phases` compares shared products with the GPU alone, bit for bit, for the eight formats that the engine shares, at the shapes of NemoChonk. Other formats stay on the GPU:
Q4_0, for example, rounds its scales like Q4_K, and the test fails if it is let in.

## Settings

`LLAMA_MOE_PROMPT_SHARE` is the smallest prompt, in tokens, that is shared. It is `2048` by default on M1 to M3 chips, and `0` turns it off. We only measured it on an M3 Pro.
On M4 and later, which have another matrix unit, it is off unless you set it: nobody has tested it there.

While it reads a prompt of 5,984 tokens, the engine takes 1.1 GiB more with sharing (5.7 GiB at its peak instead of 4.6, one launch each). The memory wired on the whole Mac does not change.

## Measurements

| Tokens | Before | Shared | Change, by text | Next 40 tokens |
|---:|---:|---:|---:|---:|
| 2,048 | 8.76 s | 8.14 s | −7.1 ± 0.4% | 2.92 → 2.87 s |
| 3,000 | 10.92 s | 10.32 s | −5.5 ± 0.9% | 3.04 → 3.03 s |
| 4,096 | 13.85 s | 12.06 s | −12.9 ± 0.0% | 3.26 → 3.22 s |
| 6,000 | 20.32 s | 17.66 s | −13.1 ± 0.1% | 2.83 → 2.80 s |

One launch per text and per version on an M3 Pro with 18 GB, three texts, the file cache emptied before each launch, the order of the versions alternating. The error is the standard error
between texts. For the 40 tokens that follow, the 256 best words and their probabilities are equal byte for byte in every case. [The data](../paper/data/sharing.csv) has one row per launch.

Under 2,048 tokens it costs time: 3.7% more at 1,030 tokens and 2.6% at 1,500 (two texts), because the GPU waits for the SSD there, not the other way round. In the server, the prompt of 5,984 tokens of
[the report](../paper/README.md#56-after-a-long-prompt) takes 17.5 s instead of 20.1 with MoEShift.

## Where the idea comes from

From MoEShift. On M4 Pro, from 1,024 tokens, it already gives the CPU some columns of the projections and the busiest experts, IQ formats included, with
its own kernels for SME, the matrix unit of that chip. On the other chips it only splits matrices in Q8_0 and MXFP4, from 2,048 tokens. This file has few of them,
so on an M3 the GPU computed nearly everything alone.

What we add is the same split on chips without SME, through Accelerate, with a share that adjusts itself, and the work needed to keep every bit:
the shapes where Accelerate keeps the order, and the rounding of Q4_K.

## What did not help

- **Skipping zeros.** 85% to 87% of the inputs of the second expert product are zeros. A kernel that gathers the tokens with the same zeros gave the same bits but took at least 42% longer: 40% to
  48% of the time of this product goes to decoding weights, and smaller groups decode them again.
- **Larger tiles on the GPU.** With weights that need no decoding at all, the same kernel does 2.20 trillion multiplications per second instead of 1.98 to 2.06. That is the most that decoding less often could bring, 7% to 11%.
