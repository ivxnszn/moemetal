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
- **Older checkpoints.** With `ctx-checkpoints` set to `2`, the previous one is kept, which
  serves an edited last message. Reading ahead makes one more per turn, so it needs `3`, as in
  the 18 GB preset. Each takes about 54 MiB of ordinary memory.
- **Short messages one token at a time.** Up to 48 new tokens, and the last four of any
  prompt, go through the decode cache instead of a batch. This takes no longer, and the
  answer starts with a warm cache.

After a restart, the conversation is read again, unless [it was kept in a file](pauses.md).

## Reading ahead

The finished exchange has to be read again without its reasoning before the next answer.
This can be done while the person is still reading, in two ways.

**By the server**, for any chat application. Set `"read-ahead": true` at the root of the configuration, as
[the 18 GB preset](../../configs/nemochonk-18gb.json) does. Once an answer is complete and nothing else has come for 0.3 s, the
server reads the exchange by itself. It only does so after streamed answers, because applications ask for titles and
tags without streaming, and not after a call to a tool. A title goes first. The next message of the same
chat waits for the end of the reading, which it needs anyway. A message from another chat, or with other tools, stops it.
A small request without streaming stops it too; the reading then starts again after it, twice at most for each answer, so that a tool which sends many of them does not wait for it each time.

Seconds before the first visible word, thinking capped at 40 tokens, medians of 3 chats on an M3 Pro with 18 GB, 8 s between messages:

| Message | Nothing read ahead | Asked by the client | By the server |
|---|---:|---:|---:|
| 2nd | 6.61 | 3.39 | **3.35** |
| 3rd | 5.13 | 3.20 | **3.15** |
| 4th | 4.88 | 3.27 | **3.29** |
| Another subject, 0.6 s after an answer | 4.12 | 4.12 | 5.53 |

The last line is the price: a question that has nothing to do with the chat, sent just after an answer, waits 1.4 s more, because the
engine finishes the batch that it has begun. Stopping sooner, 0.4 s after the start of the reading instead of 1 s, did not shorten the wait.
Each reading also costs 2 to 3 s of work, for nothing if no message follows. The answers are the
same whether the client or the server asks. They can differ from those without reading ahead, as the 3rd and 4th did here:
the prompt is cut elsewhere and the rounding changes.

**An edited message.** The first version of this option kept two checkpoints. The one that serves an edited last message was then erased by the reading,
and the whole chat was read again. Seconds before the first visible word, medians of 3 chats each
([data](../paper/data/edited-message.csv)):

| Request, after an exchange read ahead | 2 checkpoints | 3 checkpoints |
|---|---:|---:|
| The last message, changed | 6.92 | **3.80** |
| The same message again | 2.78 | 3.06 |
| The next message | 3.34 | 3.37 |

The chat was about 300 tokens long. A longer one has more to read again, so the difference should grow; we did not measure it.
The answers to the changed message differ between the columns, because the prompt is cut elsewhere, and so does the chat after it:
the small differences in the other two lines are not comparisons at equal work. The price is memory: 54 MiB for the chat in use, and a
chat of this length set aside takes about 220 MiB instead of 166. One then fits in the 384 MiB kept for them, or one and a short one, instead of two.

**By the client**, if the option is off: send the conversation with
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

With the read-ahead asked by the client. The chat, the limits and the pauses are not those of the table above.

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
