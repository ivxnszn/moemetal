# Lent experts: one copy in memory instead of two

An expert read from the SSD used to sit in memory twice: once in the macOS file cache, once in its Metal slot. Now the slot
holds no copy. The GPU reads the expert in the pages of the file itself, and the memory saved keeps other experts in the file cache.

On an M3 Pro with 18 GB, same program, same text, 800 tokens after one prompt, medians of three alternating launches:

| | Copied | Lent | Change |
|---|---:|---:|---:|
| Quiet Mac | 17.9 tok/s (17.8–17.9) | **19.9 tok/s** (19.9–20.0) | +11% |
| Another program holds 2 GiB | 16.4 tok/s (16.3–16.6) | **18.1 tok/s** (18.1–18.1) | +11% |
| Read from the SSD, quiet Mac | 98 GiB | 83 GiB | −16% |

It is on by default for NemoChonk with SSD experts. `LLAMA_MOE_LEND=0` goes back to copies. The engine also goes back to copies by itself before macOS 15,
with `LLAMA_MOE_F_NOCACHE=1`, or if the experts of a layer do not start on a memory page.

**It does not save memory.** The pages that the GPU uses are wired, as the slots were: the Mac had 10.3 to 10.5 GiB of wired memory at the peak
in both versions. Activity Monitor shows a much smaller engine (1.7 GiB instead of 5.9), because it does not count the pages of a file.

## How it works

1. **One buffer per expert.** An expert takes about 2.4 MiB and starts on a 16 KiB page of its file. The file is mapped once, and
   `newBufferWithBytesNoCopy` wraps the pages of a single expert.
2. **One residency set per layer.** To lend an expert, the engine announces the read to macOS (`F_RDADVISE`), adds the buffer to the
   `MTLResidencySet` of the layer and asks for residency. That brings in the missing pages and keeps them in memory.
3. **A table of addresses.** The expert kernels found an expert at `slot × size`. They now read its address in a table with one entry
   per slot.
4. **Eviction.** The buffer leaves the set and is released. Its pages stay in the file cache until macOS needs the memory, so an
   expert that comes back soon costs no read.

The rule that chooses which experts to keep is the same. Prompts still fill their own bank with copies.

## A failure that Metal does not report

If an expert is not in memory when the GPU reads it, the result is wrong and Metal reports no error: 1,200 wrong sums out of
1,200 in a test made for this. Three things guard against it:

- **The order.** Metal [attaches the residency sets of a queue to a command buffer when it is committed](https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets).
  The work that needs a missing expert is therefore committed after its read. This costs nothing that we can measure: +0.04 ± 0.15 ms per token, 446 groups of tokens from two texts.
- **The GPU looks.** Each use of an expert compares 12 of its bytes with those of the file. A difference stops the engine with a
  message before the token is returned. This checks only the first page of an expert, not its 2.4 MiB. It noticed experts left out of the residency set on purpose, and a file changed after the loan.
- **The table.** Before each use, the engine checks which expert was last lent to every slot.

The first published version had only the last one, and committed the work before the read ended. None of our texts was wrong: they are equal byte for byte to those
of the version that copies experts. But Apple's shader validation (`MTL_SHADER_VALIDATION=1`), which [returns 0 for an invalid read](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage), shows the mistake. Over 40 tokens of the real model,
the loss of the first version is off by 0.095 per token on average and 0.49 at most. In the corrected version it is off by 0.00005 on average and 0.0004 at most, about what rounding gives.

The comparison itself had a hole until 1 January 2027. It took the first 16 bytes, but 209 of the 14,336 experts of this file start with 64 to 288 zero bytes, and zeros are also what the GPU reads
where there is no page: it could not have noticed that one of these was missing. Each expert now has its own place to compare, the first bytes that are not zero. We found it by reading the file, not from a wrong text. The speed is the same: 19.4 tokens/s
before and after, 4 launches each, same text.

A residency set changes on one thread while another commits work that uses other experts of the same set. Apple's documentation does not say whether this is allowed.
[MLX](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/resident.cpp), written by Apple, does the same: a lock around the calls on each set, none around the commit. In our test, 500,000 changes
during 3,000 graphs of two layers gave no wrong bit. Metal's validation layer itself crashes in this case, so the validated test takes experts back between two graphs.

## The first version gained almost nothing

It read 15% less and was only 2.9% faster, below the 3% we had asked for before measuring. The GPU was not the
cause: it reads lent pages as fast as a copy (141.5 µs per product instead of 140.6). Two mistakes of ours were:

- The safety check above waited for a lock, which is held while an expert comes from the SSD. The main thread was therefore waiting
  behind early reads.
- Each expert was lent by its own thread, which took the evicted expert out before letting the next one in. Taking one out
  costs as much as lending one.

The check no longer waits, the experts of a layer are lent together, and evicted ones leave after the GPU has been told to go on. Each token measured in every
version, 882 tokens of two texts, two standard errors:

| | Time per token |
|---|---:|
| First version | 63.0 ms |
| With a check that does not wait | −2.9 ± 0.5 ms |
| With that and experts lent together, evicted ones taken out later | −6.1 ± 0.8 ms in all |

Touching the pages before taking the lock was tried after that. It adds 0.9 ± 0.2 ms for early reads only, and 1.8 ± 0.3 ms for all reads.

## Same text

- 1,200 tokens of three texts: the loss and the 256 best words with their probabilities are the same, byte for byte.
- All the texts of the table have the same SHA-256, and so do the four answers of a chat.
- `tests/test-metal-moe-phases.cpp` swaps experts between slots for 12 rounds in three weight formats, and compares every bit with
  the copy. It fails if a single expert is wrong.

## Close work

- [moeflux](https://docs.rs/crate/moeflux/latest/source/src/riir/io/expert_io.rs) also lends file pages to Metal through a residency
  set, with one buffer for the whole file of a layer. This file leaves its cache of experts for later.
- [ds4, issue 638](https://github.com/antirez/ds4/issues/638) reports what one buffer per expert avoids: a large view of a file is
  wired whole, 8 to 10 GiB more for 2 GiB used.

- [Slipstream](https://github.com/Schero94/slipstream/blob/main/BENCHMARKS.md) lets the GPU read experts straight from its own cache, without an upload copy. That is another copy than the one removed here.
- [flash-moe](https://github.com/danveloper/flash-moe) met the same problem, two caches for one memory. It deleted its own and kept the one of macOS: +38%.

Caches with one Metal buffer per expert existed before. We did not find file pages lent one expert at a time, with eviction, but we read only a few projects closely.

## Code

- Buffers, residency sets and tables: `les_lend_*` in `ggml/src/ggml-metal/bridge-cpu.mm`.
- Lending and eviction: `lend` and `retire` in `src/llama-moe-slot.cpp`.
- Kernel: `kernel_mul_mv_id` in `ggml/src/ggml-metal/ggml-metal.metal`.
