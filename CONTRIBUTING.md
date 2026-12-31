# Contributing to MoEMetal

MoEMetal is a fork of [MoEShift](https://github.com/davide-troiani/moeshift) by Davide Troiani.
Problems that also occur there are best reported there. The alpha focuses on local inference
on Macs with Apple Silicon; see the [supported LLM architectures](docs/supported-architectures.md).

## Issues and pull requests

- Search [existing issues](https://github.com/ivxnszn/moemetal/issues).
  Use the issue forms for bugs, suggestions and benchmark results.
- Open an issue before substantial changes so we can agree on scope. Small fixes
  can go straight to a pull request.
- Keep each PR focused. Describe the problem, the change and how you tested it.
  Include Mac hardware and configuration for performance or memory claims.
- Follow nearby code style, reuse existing components and discuss new
  dependencies first. Include a regression check when behavior changes.
- Review and understand everything you submit. Disclose substantial AI
  assistance in the PR description and take responsibility for the result.

There is no required reviewer count or release schedule. The maintainer reviews
and merges changes. Build outputs, model weights, generated expert files,
credentials and personal configurations must stay out of commits.

## Share benchmarks

Follow the [community benchmark instructions](benchmarks/README.md) and attach
the JSON report to a **Benchmark result** issue. Different Macs, battery use and
other applications running alongside inference are welcome: describe your
hardware, configuration and conditions manually. The runner does not collect
system or personal information. Screenshots are optional.

## Build and test

You need an Apple Silicon Mac, Command Line Tools and Python 3.10+. No model is needed:

```sh
git clone https://github.com/ivxnszn/moemetal.git
cd moemetal
scripts/check.sh
```

This builds everything in `build/` and runs all the checks that need no model file. Run it before a
pull request. To use your build with your own settings, run
`build/bin/moemetal --config ~/.config/moemetal/config.json`. [More build options](docs/build.md).

For runtime changes, also test with a real model when possible. State which
checks you ran and which require hardware or files you do not have.

## Find your way around

Most of the code comes from llama.cpp. These are the parts that make MoEMetal:

| To change | Look at | Read first |
|---|---|---|
| Which experts stay in memory | `src/llama-moe-protected-cache.h` | [Protected cache](docs/les/protected-decode-cache.md) |
| Reads from the SSD, slots, early reads, cache prior | `src/llama-moe-slot.cpp` | [Early reads](docs/les/router-prefetch.md), [cache prior](docs/les/cache-prior.md) |
| The NemoChonk graph and its router | `src/models/nemochonk.cpp` | [Architecture](docs/architecture.md) |
| Chat turns and checkpoints | `tools/server/server-context.cpp` | [Chat turns](docs/les/chat-turns.md) |
| JSON settings and their limits | `tools/server/server-les-router.cpp` | [Configuration](configs/README.md) |
| The setup wizard and its models | `tools/moe/onboarding.py`, `configs/` | |
| The terminal chat | `tools/moe/chat.py` | |

**Add a setting.** Read it with `getenv` where it is used, with a default that changes nothing. Then add
its name and its accepted range to `server-les-router.cpp`, a valid and an invalid value to
`tests/test-moemetal-router.py`, and a line to the documentation. The server refuses settings it does not know.

**Add a model to the wizard.** If its architecture is [already supported](docs/supported-architectures.md),
add a `Preset` to `tools/moe/onboarding.py` (repository, revision, exact file sizes) and a configuration
to `configs/`, and list that file in `tools/server/CMakeLists.txt` so that it gets installed.

**Tune for another Mac.** Only an M3 Pro with 18 GB was measured. `LLAMA_MOE_PROTECTED_SLOTS` is the first setting to try:
each slot costs 66 MiB with NemoChonk IQ3_S. `tune_nemochonk` in `tools/moe/onboarding.py` chooses it
from the memory of the Mac, and measurements that improve this choice are very welcome.

## Measure a change

Small gains are easy to imagine: two launches of the same build differ by about 3% on a quiet Mac, and by much more on a busy one.

- **Speed.** Compare whole launches, at least three per version, alternated (A, B, A, B, A, B), plugged in,
  with nothing else running. Use the median and give the range.
- **Same text.** At temperature 0, a pure speed change must give exactly the same text. Compare the SHA-256.
- **Quality.** A change that alters the text needs `forced-decode` and `benchmarks/compare-forced.py`,
  as shown in [the cache prior page](docs/les/cache-prior.md#measuring-it-yourself).
- **What failed is useful too.** Read [the list](docs/les/experiments.md) before you start, and add to it.

## Commits and license

Use concise English commit subjects and separate unrelated changes. Sign off
each commit with `git commit -s` to certify that you have the right to contribute
it under the project's MIT license. The sign-off must match the author identity.
Preserve existing copyright and third-party license notices.

For security reports, see [SECURITY.md](SECURITY.md).
