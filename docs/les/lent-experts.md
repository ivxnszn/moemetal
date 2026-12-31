# Lent experts: one copy in memory instead of two

An expert read from the SSD used to sit in memory twice: once in the macOS file cache, once in its Metal slot. Now the slot
holds no copy. The GPU reads the expert in the pages of the file itself, and the memory saved keeps other experts in the file cache.

On an M3 Pro with 18 GB, same program, same text, 800-token story, medians of three alternating launches:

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

If an expert is in the table but not in the residency set, the GPU computes a wrong result and Metal reports no error: 1,200 wrong sums out of
1,200 in a test made for this. Before each use, the engine checks that every slot holds the expert it should, and stops otherwise.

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
| Check that does not wait | −2.9 ± 0.5 ms |
| And experts lent together, evicted ones taken out later | −6.1 ± 0.8 ms |

Touching the pages before taking the lock was tried after that. It adds 0.9 ± 0.2 ms for early reads only, and 1.8 ± 0.3 ms for all reads.

## Same text

- 1,200 tokens of three texts: the loss and the 256 best words with their probabilities are the same, byte for byte.
- All the stories above have the same SHA-256, and so do the four answers of a chat.
- `tests/test-metal-moe-phases.cpp` swaps experts between slots for 12 rounds in three weight formats, and compares every bit with
  the copy. It fails if a single expert is wrong.

## Close work

- [moeflux](https://docs.rs/crate/moeflux/latest/source/src/riir/io/expert_io.rs) also lends file pages to Metal through a residency
  set, with one buffer for the whole file of a layer. A cache of single experts is out of its scope.
- [ds4, issue 638](https://github.com/antirez/ds4/issues/638) reports what one buffer per expert avoids: a large view of a file is
  wired whole, 8 to 10 GiB more for 2 GiB used.

We did not find a buffer per expert described elsewhere. We only read these two projects closely, so this says little.

## Code

- Buffers, residency sets and tables: `les_lend_*` in `ggml/src/ggml-metal/bridge-cpu.mm`.
- Lending and eviction: `lend` and `retire` in `src/llama-moe-slot.cpp`.
- Kernel: `kernel_mul_mv_id` in `ggml/src/ggml-metal/ggml-metal.metal`.
