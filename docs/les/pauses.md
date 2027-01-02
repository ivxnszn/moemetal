# Pauses

While the server is open, the model keeps its memory, about 7.5 GiB wired on an 18 GB Mac, even when nobody writes.
Closing the server gives it back, but the next message then has to read the whole conversation again. Two options, both off,
go at the root of the configuration:

```json
"free-memory-after": 600,
"save-conversation": true
```

- **`free-memory-after`**: after that many seconds without a message, the server stops the model. The next message loads it again.
- **`save-conversation`**: when the model stops, for that reason, because you quit the server, close its window or ask for another
  model, what it had computed for the conversation goes to a file. It comes back when the model loads again.

## Measurements

M3 Pro, 18 GB, [18 GB preset](../../configs/nemochonk-18gb.json), 2 January 2027. A conversation of 6,129 tokens (the
[long benchmark prompt](../../benchmarks/long.json) and its answer), then a short question. Time to the first visible word of the next answer,
model loading included, thinking capped at 16 tokens, temperature 0 ([data](../paper/data/pauses.csv)):

| After a pause | First visible word | Range | Runs |
|---|---:|---:|---:|
| Server restarted, conversation read again | 23.2 s | 23.0–23.5 | 3 |
| Server restarted, conversation from the file | **6.6 s** | 6.6–6.7 | 3 |
| Memory given back after 8 s without a message, conversation from the file | 6.6 s | | 1 |
| No pause | 2.5 s | | 1 |

Two corrections came after this series (series 1 in the data). The published program was then run once per case: 6.6 s from the file, 6.7 after giving the memory back, 23.3 when
everything is read again, 2.5 without a pause, and the same text as without a pause in the first two.

- **Memory.** Wired on the whole Mac: 2.5 GiB before the launch, 10.0 after the first answer, 2.1 once the memory was given back.
- **Text.** The four answers that resumed from the file are the same as the answer without a pause, character for character. Reading the conversation again gives
  another one: the prompt is then computed in one batch instead of several, and rounding changes.
- **Cost.** The file takes 233 MB for this conversation and is written once, when the model stops, in less than 0.1 s. Quitting the server took 0.7 to 1.1 s instead of 0.4 to 0.8.
- **Short pauses only.** The model was loaded again a few seconds after it stopped, so its files were probably still in the cache of macOS. After hours, loading may take longer, in both cases.

We had decided beforehand to keep the change only if the wait was at least halved, with an identical answer, and less than 2 s more to quit. We had not written what the answer should be compared with:
it is the one without a pause, since reading again changes it. Quitting during a long reading was not compared with a server without the option.

## What to know before turning it on

- **The conversation is on your disk.** The file holds its text and everything computed from it, without encryption of its own. It sits in
  `~/Library/Caches/moemetal/conversations`, a folder that only your account can open. It is removed once it has been taken back, and when the server starts without the
  option or without that model.
- **One conversation per model**: the last one that the model worked on. If your application asks for a title or tags after the answer, turn on
  [`read-ahead`](chat-turns.md#reading-ahead) too. Otherwise the file holds that small request instead of your conversation.
- **Only for the same model and settings.** With another file, setting or version of MoEMetal, the conversation is read again.
- **Quitting while the model reads a long prompt** saves nothing. That took 13.3 s in our test: the server waits 3 s for the file, then up to 10 s for the model, as it did before.
- **A damaged file costs only time.** With a file cut to a quarter of its size, the model stopped, loaded again without it, and the first word came after 27.1 s.
- Not with an image projector (`mmproj`): nothing is saved then. Tried with NemoChonk only.

## Where it comes from

llama.cpp can already stop its model when nothing comes (`--sleep-idle-seconds`). MoEShift does not pass that option on, and the prompt is lost with the model.
Saving the state of a prompt is an old option of llama.cpp (`--slot-save-path`). It leaves out the checkpoints, and a model with recurrent layers cannot do without them:
it reads everything again. Two open pull requests save them too, [20819](https://github.com/ggml-org/llama.cpp/pull/20819) and
[24028](https://github.com/ggml-org/llama.cpp/pull/24028). The first one reports 75 ms instead of 23 s on a 27B model.
[Slipstream](https://github.com/Schero94/slipstream/blob/main/BENCHMARKS.md) and [Inferrax](https://github.com/erfanzar/inferrax/blob/main/BENCHMARKS.md) also keep prompts on the SSD
across restarts. What we add is the same for this model, done by the server itself: when to save, when to give the memory back, and what to do with a file that no longer fits.
