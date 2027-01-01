# Chat turns

With experts on the SSD, the wait before an answer depends less on the length of the
message than on how many separate batches read their own experts. NemoChonk also has
recurrent state that cannot be rolled back, so a new turn can only resume from a saved
checkpoint. Its template drops the previous reasoning, so every turn has to go back.

For NemoChonk with SSD experts, the server now does three things when `cache_prompt` is on:

- **One split.** The prompt is cut once, four tokens before its end, and the checkpoint is
  taken there. The next turn resumes from that point. Before, a prompt could be cut in three,
  and in a short chat the only checkpoint stayed near the first message, so the wait grew
  with every turn.
- **Two checkpoints.** With `ctx-checkpoints` set to `2`, the previous one is kept, which
  serves an edited last message. Each takes about 54 MiB of ordinary memory.
- **Short messages one token at a time.** Up to 48 new tokens, and the last four of any
  prompt, go through the decode cache instead of a batch. This takes no longer, and the
  answer starts with a warm cache.

## Reading ahead

The finished exchange has to be read again without its reasoning before the next answer.
A client can ask for it while the person is still reading: send the conversation with
the answer, an empty user message and `max_tokens` set to `0`.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemochonk", "max_tokens": 0, "cache_prompt": true,
  "messages": [
    {"role": "user", "content": "Why is the sky blue?"},
    {"role": "assistant", "content": "The answer, without its reasoning."},
    {"role": "user", "content": ""}
  ]
}'
```

Use the same template options as in the chat itself. If the next message arrives early, it
waits for this request, which does work that it needs anyway. If it never comes, the Mac
has worked a few seconds for nothing.

## Measurements

Seconds to read each message, before the model starts to think, on an M3 Pro with 18 GB, medians of three runs, answers of up to
150 tokens. [The report](../paper/README.md#55-waiting-in-a-chat) also gives the time to the first visible word:

| Message | Upstream | MoEMetal | MoEMetal, read-ahead |
|---|---:|---:|---:|
| 1st | 3.80 | 2.98 | 2.99 |
| 2nd | 3.87 | 3.06 | **0.96** |
| 3rd | 4.70 | 2.93 | **0.67** |
| 4th | 5.24 | 2.32 | **0.64** |

Each read-ahead took 2.07 to 2.91 s. The first message gains from [early reads in prompts](prompt-reads.md) only. The next ones also resume from a later point
than upstream, so the gain grows with the chat.
