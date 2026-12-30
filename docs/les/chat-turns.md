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

Seconds before the first token on an M3 Pro with 18 GB, medians of three runs, answers of up to
150 tokens:

| Message | Upstream | One split | One split and reading ahead |
|---|---:|---:|---:|
| 1st | 3.80 | 4.17 | 4.01 |
| 2nd | 3.79 | 4.28 | **1.14** |
| 3rd | 4.67 | 4.09 | **0.85** |
| 4th | 5.15 | 3.36 | **0.82** |

Each read-ahead took 3.05 to 4.05 s. Without it, the first two messages wait slightly longer than
upstream, and the gain only appears as the chat grows.
