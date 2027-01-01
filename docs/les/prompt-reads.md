# Reading a prompt while the GPU computes

To read a prompt, NemoChonk computes all its tokens together, one layer after another. Each layer first needs every expert that at least one token
chose: 148 to 170 of 512 for 60 tokens, 306 to 343 for 500. Up to 1,023 tokens, the engine read these experts, then
computed the layer, then read the next ones. The SSD did nothing during the computation, a fifth to two fifths of the wait.

The router of the next expert layer now runs early, for every token of the prompt, as it already does [while writing](router-prefetch.md).
Each token names 16 likely experts. Those that most tokens name are read first, into the macOS file cache, until the real
routers have chosen. The layer then reads all its experts as before, and finds part of them in memory.

- **Same text.** The guess only decides what is read early. A wrong one costs time, never a wrong result.
- **After an empty cache, the answer starts faster too.** The experts stay in the file cache, where the first tokens of the answer find many of them.

Guesses are good: in ten prompts of 60 to 2,048 tokens, 90% to 99% of the experts read early were needed.

## Settings

`LLAMA_MOE_PROMPT_AHEAD` is the largest batch, in tokens, that works this way. It is `2560` by default. Larger batches choose nearly all
the experts, so the engine reads whole layers in a row, straight into the memory of the GPU, as MoEShift does from 1,024 tokens.
`0` turns early reads off for prompts. They only apply to NemoChonk with SSD experts on Metal.

## Measurements

| Tokens | Before | Read ahead | Change, by text | Next 40 tokens | Experts read |
|---:|---:|---:|---:|---:|---:|
| 60 | 3.15 s | 2.65 s | −15.8 ± 0.3% | 3.10 → 2.69 s | 4,531 |
| 200 | 5.34 s | 4.45 s | −16.6 ± 0.7% | 3.13 → 2.48 s | 7,634 |
| 500 | 6.96 s | 5.32 s | −23.6 ± 0.6% | 3.17 → 2.73 s | 8,981 |
| 1,000 | 8.86 s | 6.17 s | −30.3 ± 0.2% | 3.21 → 2.88 s | 9,926 |
| 2,048 | 9.85 s | 8.13 s | −17.5 ± 1.5% | 3.03 → 2.85 s | 10,917 |
| 2,560 | 10.06 s | 9.43 s | −6.3 ± 0.4% | 3.04 → 2.89 s | 11,270 |
| 3,000 | 10.33 s | 10.72 s | +3.7 ± 0.4% | 3.01 → 2.84 s | 11,456 |

One launch per text and per version on an M3 Pro with 18 GB, three texts, the file cache emptied before each launch, the order of the versions alternating. The
error is the standard error between texts. "Next 40 tokens" is the time to go on with the same text, one token at a time. In every
case, the predictions for these 40 tokens are equal byte for byte. The limit was raised for this test: early reads lose at 3,000 tokens, which is why it is 2,560. From 2,048 tokens on, both versions [share the work with the CPU](prompt-share.md).
[The data](../paper/data/reading.csv) has one row per launch.

## In a chat

The table above starts with an empty file cache. From the second message on, the cache holds many experts of the last answer. We first forgot to
test that case, and early reads were then nearly useless: 3.53 s without them and 3.61 with them for the second message of our test chat.
We counted the experts in memory at the moment each layer needs them, one launch per version, for the 123 tokens of that message read together:

| Version | Read early | In memory when needed, of 6,185 | Waiting for the SSD |
|---|---:|---:|---:|
| No early reads | 0 | 2,180 | 2.20 s |
| Early reads, first version | 1,954 | 2,170 | 2.32 s |
| Experts already in memory are not read again | 1,313 | 2,633 | 2.03 s |
| The same, and pages read early are dropped once their layer has copied them | 1,237 | 3,112 | 1.82 s |

The first version read 1,954 experts early and still found no more in memory: the likely reason is that each new page pushed out an old one that a later layer needed.
Layers read their own experts past the file cache, so those push nothing out. The engine now works as in the last line, once an answer has been written
(at least 32 tokens, those of a message of up to 48 tokens included). On an empty cache it keeps the pages, because there is room for them.

What dropping the pages brings, three chats with and three without, same answers:

| New tokens | Pages kept | Pages dropped | Speed of the answer after it |
|---:|---:|---:|---:|
| 78 | 2.53 s | 2.33 s (−8%) | 17.0 → 17.3 tok/s |
| 113 | 3.46 s | 3.02 s (−13%) | 17.1 → 17.2 tok/s |
| 127 | 3.44 s | 3.15 s (−8%) | 16.8 → 16.6 tok/s |
| 210 | 4.92 s | 4.48 s (−9%) | 14.8 → 15.2 tok/s |
| 307 | 5.38 s | 4.86 s (−10%) | 14.7 → 15.1 tok/s |
| 308 | 5.28 s | 4.87 s (−8%) | 16.0 → 16.0 tok/s |
| 311 | 5.61 s | 5.15 s (−8%) | 16.6 → 16.7 tok/s |
| 575 | 6.45 s | 5.94 s (−8%) | 15.7 → 15.7 tok/s |
| 1,088 | 7.25 s | 6.91 s (−5%) | 16.2 → 16.6 tok/s |

Until 1 January, the engine forgot this rule when the exchange had been [read ahead](chat-turns.md#reading-ahead), because that reading only takes four single-token steps.
A second reading of the code showed it. Three chats before and three after the correction, each exchange read ahead, same answers ([data](../paper/data/read-ahead.csv)):

| New tokens | Before | After | First visible word |
|---:|---:|---:|---:|
| 197 | 4.27 s | 3.97 s (−7%) | 6.85 → 6.47 s |
| 515 | 5.76 s | 5.37 s (−7%) | 8.52 → 7.95 s |
| 247 | 4.67 s | 4.48 s (−4%) | 7.64 → 7.25 s |

And what early reads bring in all, in a chat with three pasted texts, three runs with them and three without (`LLAMA_MOE_PROMPT_AHEAD=0`), same answers:

| New tokens | Off | On | Speed of the answer after it |
|---:|---:|---:|---:|
| 54, first message | 3.81 s | 3.04 s (−20%) | 16.7 → 17.2 tok/s |
| 308 | 5.69 s | 4.83 s (−15%) | 16.0 → 16.1 tok/s |
| 575 | 7.48 s | 5.78 s (−23%) | 16.1 → 16.1 tok/s |
| 307 | 5.89 s | 4.84 s (−18%) | 15.5 → 15.3 tok/s |

## Where the idea comes from

[boris-timofeenko/moeshift](https://github.com/boris-timofeenko/moeshift) published it on 20 December 2026 for Qwen4 (commit `484bdb22`), and reports
15% and 20% shorter prompts in the turns of an agent. It reads the guesses straight into the memory of the next layer, for 64 to 1,023 tokens.
We wrote our own version for NemoChonk, with three differences: the experts go to the file cache, early reads stop as soon as
the real choice is known, and the limit is 2,560 tokens.

We also tried to read straight into the memory of the next layer. Prompts were 0.5% to 4% shorter on two texts, but the 40
tokens after them took 12% to 28% longer, because nothing stayed in the cache.

## What did not help

- **Another order.** Counting only the first 8 guesses of each token changed the time by up to 4%, in both directions. Giving more weight to the best
  guesses gained 0.2% to 1.5%, below the 2% that we had asked for beforehand to add a rule.
- **The first expert layer.** Nothing predicts its experts, but the engine could read it whole during the three dense layers before it. −0.4 ± 0.4% over
  ten cases. Its own wait was shorter by up to 0.25 s, and the computation longer by nearly as much. We do not know why.
- **More reading threads.** 8 or 12 instead of 4 changed nothing on one text of 200 tokens.
- **Small groups.** Up to 48 new tokens are read one at a time. Groups of 2, 4 or 8 took longer: they read as many experts per token, and lose early reads.
- **Reading the real choice earlier.** The router of a layer only needs what enters the layer, so its real experts could be read during its own
  attention, as while writing. Same text, but one launch each gave −1.5% at 1,000 tokens, −0.3% at 500 and +0.3% at 200. The guesses had
  already filled that time, and the SSD never stops.
- **Separate threads for the copies.** At the second message of a chat, half of the experts are already in memory. Copying one takes 0.29 ms and keeps one of the four reading
  threads away from the SSD, about 0.2 s in all by our count. With other threads for these copies, reading changed by −0.3% to +1.0% over four messages, 3 chats each: nothing to gain, the SSD is the limit.
- **Experts partly pushed out of memory.** We feared many small reads. There were 58 of them among 6,185.
