# Router-guided early reads

Without early reads, a NemoChonk token on an M3 Pro spent about as much
time waiting for missing experts as computing. Early reads use the time the SSD
would otherwise sit idle while the GPU works.

```json
{
  "LLAMA_MOE_PROTECTED_SLOTS": 65,
  "LLAMA_MOE_ROUTER_PREFETCH": 5
}
```

`LLAMA_MOE_ROUTER_PREFETCH` is the number of experts considered ahead for the next
expert layer, from `0` (off, the default) to `16`. It only applies to NemoChonk with
SSD experts on Metal.

## How it works

1. **Predict.** When an expert layer starts, the graph also evaluates the router of
   the next expert layer on the current streams, with that layer's own read weights
   and norm. On an M3 Pro trace, the first five predictions were right 80% of the
   time among experts that were not in memory.
2. **Read.** Once the current layer has its own experts, the predicted ones that are
   missing are read, best first, three at a time.
3. **Settle.** The real router always decides. A read still running for an expert the
   layer needs is waited for instead of being started again. A useless read that has
   not started is dropped, and the slot goes back to the expert it was taken from.

Predictions never change which experts run, so the output is the same with or without
early reads. A wrong prediction costs one read of about 2.4 MiB and possibly one
eviction.

Running the next router early is not a new idea. [Slipstream](https://github.com/Schero94/slipstream) does it by
default for other models, and [boris-timofeenko/moeshift](https://github.com/boris-timofeenko/moeshift) did it for Qwen4 in
MoEShift, while reading prompts and while writing. For NemoChonk, [prompts](prompt-reads.md) have their own version.

## Choosing a value

The SSD is the limit: on this Mac it tops out near 4.5 GB/s for random experts, so
every useless read delays a useful one. 4 to 6 gave the same speed within noise and 8
was slower. Predicting two layers ahead was also tried. It did not help, because its
accuracy is lower and the extra router costs GPU time.

## Related changes

- **Direct reads, no longer in the preset.** `LLAMA_MOE_F_NOCACHE=1` reads experts straight into their Metal
  slots and leaves the macOS file cache alone. The first versions of the preset used it. With nothing else open, going through the
  cache is faster, because macOS keeps part of the experts in free memory: 17.3 tokens/s against 16.3 on the story, four
  runs each. With 2 GiB used by another program, the two were equal within 1%. That was before [lent experts](lent-experts.md), which direct reads turn off, so they should now be slower in both cases. Not measured again.
- **Lossless BF16 routers.** The router weights are stored as F32 in the GGUF. When
  the low 16 bits of every value are zero, the loader keeps them as BF16: half the
  memory traffic, same results.
- **No blocking wait on the router.** A layer whose predecessor was still waiting for
  the SSD could only start its own reads after all resident work had finished. The
  encoder now keeps polling the router result.
- **Slots per layer.** From 49 protected slots, NemoChonk Nano gives more slots to
  early layers and fewer to late ones, for the same total.
