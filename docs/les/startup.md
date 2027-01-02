# The first message

The server used to load the model only when the first message came. The person then waited for the whole load, after having
typed a question while nothing happened. Two changes:

- **The model can load before the first message.** `moemetal-chat` asks for it as soon as it opens, if the server has only one
  model. The chat then takes the memory of the model (about 7.5 GiB) before any question. For other applications, put the name
  of the model at the root of the configuration:

  ```json
  "load-on-startup": "nemochonk"
  ```

  An application can also ask for it, with `POST /models/load` and `{"model": "nemochonk"}`. The answer comes when the model is
  ready, closing the connection cancels the load, and another model that was loaded is stopped. The option is off by default,
  because the model then takes its memory as soon as the server starts. With [`free-memory-after`](pauses.md), it gives it back
  if no message comes.
- **Loading is shorter**, for every model with a fixed context size and number of GPU layers, like our presets. The engine
  measured how the model would fit in memory, then gave up because the configuration had already decided. And it computed two
  tokens to learn if the end of a conversation can be removed, when the answer is no for a model with recurrent layers, unless it
  takes snapshots. Both are gone, and the server now looks every 10 ms, not 100, if the model is ready.

## Measurements

M3 Pro, 18 GB, plugged in, 2 January 2027. One short question to a server that has just opened. Time from sending it to the first
visible word, thinking capped at 16 tokens, temperature 0. The programs take turns. MoEMetal uses its
[18 GB preset](../../configs/nemochonk-18gb.json), MoEShift (`485b8f2`) its own settings for this model ([data](../paper/data/startup.csv)):

| Question sent | Program | First visible word, median | Range | Runs |
|---|---|---:|---:|---:|
| at once | MoEShift | 7.35 s | 6.93–7.55 | 5 |
| at once | MoEMetal before these changes | 6.84 s | 6.52–6.84 | 5 |
| at once | MoEMetal | **6.06 s** | 5.95–6.23 | 5 |
| after 10 s | MoEShift | 8.46 s | 8.37–8.70 | 3 |
| after 10 s | MoEMetal, model not loaded early | 6.31 s | 6.30–6.42 | 3 |
| after 10 s | MoEMetal, model loaded early | **3.37 s** | 3.24–3.39 | 3 |

Without the early load, a question sent after 10 s waits longer than one sent at once, most of all with MoEShift. We did not look for the reason.

These are series 3 and 4 of the data. Series 1 and 2, measured earlier the same day with a first version of the change, gave 7.12 s before,
6.21 s after, and 3.40 s with the early load. They also show that loading early costs nothing to a question sent at once: 6.12 s (3 runs), 6.21 without.
The answer is the same in the 46 runs, character for character. We had decided beforehand to keep the shorter loading if it saved at least 0.4 s, and
the early one if it saved at least 2 s after 10 s without costing more than 0.3 s to a question sent at once.

**What is left.** In a profile of the load before these changes, two thirds of the time spent opening the model file (907 samples of
1,367) goes to macOS, which makes the fixed weights resident for the GPU. We did not try to shorten it.

**Limits.** One Mac, one model. The model had been used a few minutes before, so its files were probably still in the cache of macOS: a
first launch of the day may take longer, and loading early then hides more. The times of [pauses](pauses.md) were measured before these changes.

## Two errors found on the way

- The first version made the router pass an option that the model process refused, so no model could load. All the tests of the router
  passed: they use a stand-in for the model process, which accepts anything. A test now starts the real one with the options of the router.
- Ctrl-C during the load could take 10 s: the model process waited for a loop that had not started. Opened with the early load, then stopped
  0.5 or 1.5 s later, the first version took 10 s in 3 runs of 4. The final one took at most 0.7 s in 8 runs, up to 3.5 s after the
  opening, and left no process behind ([data](../paper/data/startup-stop.csv)). The automated tests do not cover this, because their
  stand-in always stops at once. The code at fault is older than this change,
  but loading early would have made the case more common.

## Where it comes from

The router of llama.cpp has both [`load-on-startup` and `/models/load`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
We kept the names, not every detail: there, `load-on-startup` is set for each model, and `/models/load` answers at once. MoEShift has its own
router, which loads the model when a message comes.
