# Faster kernels for NemoChonk, same bits

Two changes to the Metal code that multiplies weights. Both give exactly the same numbers as before.

| | GPU time per token | Extra memory |
|---|---:|---:|
| [Expert kernels with no idle lanes](#expert-kernels-with-no-idle-lanes) | −1.22 ± 0.11 ms | none |
| [Dense layers skip the zeros](#dense-layers-skip-the-zeros) | −0.51 ± 0.09 ms | None: the copy replaces the original in memory |

## Expert kernels with no idle lanes

A Metal SIMD group has 32 lanes. In the llama.cpp kernels for IQ formats, each lane multiplies one chunk of 32 weights,
then the lanes are added up. A row of 1,024 weights or more keeps every lane busy. The first product of a NemoChonk
expert has rows of **768** weights, so 24 chunks: 8 lanes out of 32 did nothing.

llama.cpp fixed the same problem for rows of 32 to 512 weights ([28086](https://github.com/ggml-org/llama.cpp/pull/28086) and
[28692](https://github.com/ggml-org/llama.cpp/pull/28692), by masterFoad): several lanes share a chunk and split the rows. That
needs a number of chunks that divides 32, which 24 does not.

### What changes

`kernel_mul_mv_nemo_iq_768_impl` works on 16 rows at a time, in three steps:

| Lanes | Work |
|---|---|
| 0 to 23 | One chunk each, on rows 0–3, then 4–7, then 8–11 |
| 24 to 31 | Three chunks each, on rows 12–15: 8 × 3 = 24 chunks |

Every lane now has work at every step. **The result keeps the same bits.** The parts of rows 12 to 15 go back to the lane of their
chunk (`simd_shuffle`) before the final sum, so the additions happen in the same order as before.

`kernel_mul_mv_nemo_iq_impl`, for the second product (4,096 weights per row), keeps the usual layout and only moves one row
pointer instead of up to five.

Both cover IQ3_S, IQ3_XXS and IQ2_S, for one token at a time. An M4 Pro keeps the kernels MoEShift chose for it. Other
Macs use these, but only an M3 Pro was measured.

### Measurements

M3 Pro, 14 GPU cores, 30 December 2026.

**In the model.** The two versions alternate token by token inside one launch, over three launches and 168 comparisons. Expert
reads are turned off (`LLAMA_MOE_SKIP_READ=1`), so the text means nothing but the computation is the same, without the noise of
the SSD:

| Kernels | Change per token |
|---|---:|
| 768-weight rows | −0.93 ± 0.14 ms |
| 4,096-weight rows | −0.06 ± 0.09 ms |
| Both | **−1.22 ± 0.11 ms**, 3.5% of the GPU time |

Trimmed means, plus or minus two standard errors, found by resampling groups of 10 comparisons. The rule set before measuring was to keep the
change above 0.3 ms. The gain of the 4,096-weight rows does not show in the model on its own; the table below shows it for the kernel alone.

*Correction, 30 December 2026: this page first gave errors of 0.03 to 0.04 ms. They were one standard error, from a formula that is wrong for a
trimmed mean. The gains themselves have not changed.*

**Alone.** Ten experts per product, real weights, time given by the GPU, median of 12 passes over 60 products:

| Product | Format | Before | After | Change |
|---|---|---:|---:|---:|
| First, 768 × 4,096 | IQ3_S | 177.4 µs | 136.0 µs | −23% |
| First, 768 × 4,096 | IQ3_XXS | 164.4 µs | 121.9 µs | −26% |
| Second, 4,096 × 768 | IQ3_S | 133.6 µs | 130.4 µs | −2% |
| Second, 4,096 × 768 | IQ3_XXS | 125.1 µs | 115.3 µs | −8% |
| Second, 4,096 × 768 | IQ2_S | 121.5 µs | 113.4 µs | −7% |

**Same output.** On three texts and 450 tokens, the log loss, the 256 most likely tokens and their probabilities are equal
byte for byte with the old and new kernels. `test-metal-moe-phases` compares the products bit by bit.

## Dense layers skip the zeros

Between its two products, a NemoChonk layer uses a squared ReLU: every negative value becomes exactly zero. A zero input makes a
whole column of the second product useless. Share of zeros on 60 tokens of three texts (English documentation, code, French):

| Second product of | Zeros |
|---|---|
| Experts | 87%, 87%, 85% |
| The 4 dense layers | 73%, 72%, 72% |
| Shared experts | 51%, 53%, 51% |

Using these zeros is a known idea: [ReLU Strikes Back](https://arxiv.org/abs/2310.04564) skips rows and columns, and
[2:4 activation sparsity](https://arxiv.org/abs/2503.16672) uses the zeros of squared ReLU on H100 GPUs. GGUF files store weights by row, so the weights to skip
are scattered. For the 4 dense layers (12,288 × 3,072, Q8_0), the engine makes a copy **stored by column** when it writes its first token.
`kernel_mul_mv_nemo_columns_q8_0_f32` then only reads the columns whose input is not zero.

**The bits do not change.** The kernel keeps the partial sums of the original one, and their order. Only terms equal to zero
are missing. `test-metal-moe-phases` checks this for inputs with no zero, some, and nothing else.

### Measurements

Alone, with real weights and the real positions of the zeros: 289.7 µs → 151.4 µs per layer (−48%). In the model, alternating token by token
over three launches and 348 comparisons: **−0.51 ± 0.09 ms per token** (trimmed mean, two standard errors, median −0.55), 1.6% of the GPU time.

The copy takes 153 MiB. Only prompts still read the original, so it then leaves the residency set: its pages can go, and Metal brings them back for a prompt. Before that,
both stayed wired, which cost as much as 2.3 protected slots. Over 3 launches each, same text, medians, the Mac keeps 9.8 GiB wired while writing instead of 10.0, and reads 82.6 GiB from the SSD instead of 83.3. `LLAMA_MOE_SPARSE_FFN=0` turns it off. Prompts still use the original weights.

## What did not help

| Attempt | Result |
|---|---|
| Lookup tables in half precision, signs applied with XOR, 2 to 8 rows per SIMD group | 11% to 30% slower |
| The same with 8 rows per SIMD group for IQ3_XXS | 23% to 56% slower |
| The M4 Pro kernels of MoEShift on this M3 Pro | 0.1 to 0.2 ms less per token at best, not kept |

## Next

**Experts by column.** On its own, a kernel that reads the second matrix of IQ3_XXS experts by column takes 42% less time (116.7 µs → 68.2 µs for ten
experts of layer 8, 91% of zeros). It is not in the engine: expert files store weights by row, so each expert would have to be converted after it is
read from the SSD. The gain, about 1 ms per token at best, could go into that conversion.
