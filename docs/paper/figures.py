"""Draws the figures of the report from data/*.csv: python3 docs/paper/figures.py. Standard library only.

With --tables, prints the tables of the report instead."""
import csv
import statistics
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def rows(name, **where):
    with open(HERE / "data" / name, newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in where.items())]


def spread(values):
    values = [float(v) for v in values]
    return statistics.median(values), min(values), max(values)


class Figure:
    def __init__(self, name, width, height, title, subtitle):
        self.name, self.width, self.height, self.parts = name, width, height, []
        self.head = f"{title}. {subtitle}"
        self.text(24, 32, title, size=17, weight=600)
        self.text(24, 53, subtitle, color=MUTED)

    def text(self, x, y, value, color=INK, size=13, anchor="start", weight=400):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1.0, dash=""):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                          f'stroke-width="{width}"{extra}/>')

    def path(self, points, color):
        d = " ".join(f"{'L' if i else 'M'}{x:.1f} {y:.1f}" for i, (x, y) in enumerate(points))
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
                          'stroke-linecap="round"/>')

    def dot(self, x, y, color, tip=""):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{SURFACE}" '
                          f'stroke-width="2"><title>{escape(tip)}</title></circle>')

    def bar(self, x, y, width, height, color, tip=""):
        r = min(4, width)
        self.parts.append(f'<path d="M{x:.1f} {y:.1f}h{width - r:.1f}q{r} 0 {r} {r}v{height - 2*r:.1f}q0 {r} -{r} {r}'
                          f'h-{width - r:.1f}z" fill="{color}"><title>{escape(tip)}</title></path>')

    def legend(self, x, y, entries):
        for color, label in entries:
            self.parts.append(f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="3" fill="{color}"/>')
            self.text(x + 18, y, label)
            x += 18 + 7.1*len(label) + 22

    def save(self):
        body = "\n".join(self.parts)
        (HERE / f"{self.name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" '
            f'height="{self.height}" font-family="{FONT}" role="img" aria-label="{escape(self.head, quote=True)}">\n'
            f'<rect width="{self.width}" height="{self.height}" fill="{SURFACE}"/>\n{body}\n</svg>\n')
        print(f"{self.name}.svg")


class Panel:
    """A plot area with one x axis and one y axis."""

    def __init__(self, figure, box, xrange, yrange, xticks, yticks, xlabel, ylabel):
        self.f, (self.x, self.y, self.w, self.h) = figure, box
        self.xr, self.yr = xrange, yrange
        for value in yticks:
            figure.line(self.x, self.py(value), self.x + self.w, self.py(value))
            figure.text(self.x - 8, self.py(value) + 4, f"{value:g}", MUTED, 12, "end")
        for value in xticks:
            figure.text(self.px(value), self.y + self.h + 20, f"{value:g}", MUTED, 12, "middle")
        figure.text(self.x + self.w/2, self.y + self.h + 42, xlabel, MUTED, 12, "middle")
        figure.text(self.x - 30, self.y - 14, ylabel, INK, 13, weight=600)

    def px(self, value):
        return self.x + self.w*(value - self.xr[0])/(self.xr[1] - self.xr[0])

    def py(self, value):
        return self.y + self.h*(1 - (value - self.yr[0])/(self.yr[1] - self.yr[0]))

    def series(self, points, color, tip="{x:g}: {y:.2f}"):
        """points: (x, y) or (x, y, low, high)."""
        for x, _, *ends in points:
            if ends:
                self.f.line(self.px(x), self.py(ends[0]), self.px(x), self.py(ends[1]), color, 1.5)
        self.f.path([(self.px(p[0]), self.py(p[1])) for p in points], color)
        for x, y, *_ in points:
            self.f.dot(self.px(x), self.py(y), color, tip.format(x=x, y=y))


OLD, NEW = "original", "new"
STEPS = [
    (("MoEShift", 6, 0, 0, 0, OLD, 0, 0), "MoEShift, its own settings"),
    (("MoEShift", 65, 0, 0, 0, OLD, 0, 0), "MoEShift, 65 protected slots"),
    (("MoEMetal", 65, 0, 0, 0, OLD, 0, 0), "MoEMetal, same settings"),
    (("MoEMetal", 65, 1, 0, 0, OLD, 0, 0), "+ direct SSD reads"),
    (("MoEMetal", 65, 1, 5, 0, OLD, 0, 0), "+ early reads"),
    (("MoEMetal", 65, 1, 5, 0.1, OLD, 0, 0), "+ cache prior 0.1"),
    (("MoEMetal", 65, 1, 5, 0.2, OLD, 0, 0), "cache prior 0.2 instead"),
]
FINAL = [
    (("MoEShift", 6, 0, 0, 0, OLD, 0, 0), "MoEShift, its own settings"),
    (("MoEMetal", 6, 0, 5, 0, NEW, 0, 0), "MoEMetal, 6 slots"),
    (("MoEMetal", 65, 0, 5, 0, NEW, 1, 0), "MoEMetal, 65 slots"),
    (("MoEMetal", 65, 0, 5, 0.1, NEW, 1, 0), "65 slots, cache prior 0.1"),
    (("MoEMetal", 65, 0, 5, 0.2, NEW, 1, 0), "65 slots, cache prior 0.2"),
]
LENT = [
    (("MoEShift", 6, 0, 0, 0, OLD, 0, 0), "MoEShift, its own settings"),
    (("MoEMetal", 6, 0, 5, 0, NEW, 0, 0), "MoEMetal, 6 slots, copied"),
    (("MoEMetal", 6, 0, 5, 0, NEW, 0, 1), "MoEMetal, 6 slots"),
    (("MoEMetal", 65, 0, 5, 0, NEW, 1, 0), "MoEMetal, 65 slots, copied"),
    (("MoEMetal", 65, 0, 5, 0, NEW, 1, 1), "MoEMetal, 65 slots"),
    (("MoEMetal", 65, 0, 5, 0.1, NEW, 1, 1), "65 slots, cache prior 0.1"),
    (("MoEMetal", 65, 0, 5, 0.2, NEW, 1, 1), "65 slots, cache prior 0.2"),
]
IN_USE = [  # Measured before the dense layers skipped their zeros.
    (("MoEShift", 6, 0, 0, 0, OLD, 0, 0), "MoEShift, its own settings"),
    (("MoEMetal", 65, 1, 5, 0, NEW, 0, 0), "MoEMetal, 65 slots, direct reads"),
    (("MoEMetal", 65, 0, 5, 0, NEW, 0, 0), "MoEMetal, 65 slots, macOS file cache"),
]
SERIES = [("final", FINAL), ("final, 2 GiB in use", IN_USE), ("cache size, 2 GiB in use", FINAL),
          ("lent experts, first version", LENT), ("lent experts", LENT), ("lent experts, 2 GiB in use", LENT),
          ("final, lent experts", LENT), ("final, lent experts, 2 GiB in use", LENT),
          ("final, prompts read ahead", LENT), ("final, prompts read ahead, 2 GiB in use", LENT)]
COLUMNS = ("engine", "protected_slots", "direct_reads", "early_reads", "cache_prior", "expert_kernels", "sparse_dense_layers",
           "lent_experts")

def step(data, key):
    return [r for r in data if tuple(r[c] for c in COLUMNS) == tuple(map(str, key))]


def bars(name, title, experiment, steps, memory=False):
    """One bar per version. The memory goes in a column on the right."""
    data = rows("speed.csv", experiment=experiment)
    steps = [(key, label) for key, label in steps if step(data, key)]
    if not steps:
        return
    f = Figure(name, 760, 112 + 40*len(steps), title,
               f"Tokens per second, 800 tokens after one prompt. Median of {len(step(data, steps[0][0]))} runs, line from lowest to highest.")
    f.legend(24, 82, [(GRAY, "MoEShift"), (BLUE, "MoEMetal, same text"), (ORANGE, "MoEMetal, text changes")])
    left, scale = 250, 13.0 if memory else 17.5
    if memory:
        f.text(736, 82, "Wired memory", MUTED, 12, "end")
    for i, (key, label) in enumerate(steps):
        runs = step(data, key)
        values = [r["tokens_per_s"] for r in runs]
        middle, low, high = spread(values)
        y = 104 + 40*i
        f.text(left - 12, y + 15, label, anchor="end")
        f.bar(left, y, middle*scale, 22, GRAY if key[0] == "MoEShift" else ORANGE if key[4] else BLUE, f"{label}: {', '.join(values)}")
        f.line(left + low*scale, y + 11, left + high*scale, y + 11, INK, 1.5)
        f.text(left + high*scale + 10, y + 15, f"{middle:.1f}", weight=600)
        if memory:
            f.text(736, y + 15, f"{median(runs, 'peak_wired_MiB', 1024):.1f} GiB", MUTED, 13, "end")
    f.line(left, 98, left, 104 + 40*len(steps) - 12, MUTED)
    f.save()


def final():
    bars("final", "Before and after", "final, prompts read ahead", LENT, memory=True)


def ablation():
    bars("ablation", "One change at a time, before changes 8 to 12", "ablation", STEPS)


def prior():
    data = rows("quality.csv", series="final")
    if not data:
        return
    f = Figure("prior", 760, 400, "What the cache prior buys, and what it costs",
               "The model reads fixed texts one token at a time. 2,400 tokens per text at most, 65 protected slots.")
    texts = list(dict.fromkeys(r["text"] for r in data))
    f.legend(24, 82, list(zip((BLUE, ORANGE, AQUA), texts)))
    top = max(float(r["cache_prior"]) for r in data)
    ticks = [0, 0.1, 0.2, 0.3]
    speed = Panel(f, (60, 136, 270, 190), (0, top), (10, 26), ticks, (10, 14, 18, 22, 26), "Cache prior", "Tokens per second")
    loss = Panel(f, (440, 136, 270, 190), (0, top), (-0.04, 0.08), ticks, (-0.04, 0, 0.04, 0.08), "Cache prior",
                 "Change in log loss, ± 2 standard errors")
    f.line(loss.x, loss.py(0), loss.x + loss.w, loss.py(0), MUTED, 1.5, "6 4")
    for i, (text, color) in enumerate(zip(texts, (BLUE, ORANGE, AQUA))):
        mine = [r for r in data if r["text"] == text]
        speed.series([(float(r["cache_prior"]), 1000/float(r["ms_per_token"])) for r in mine], color, text + ", {x:g}: {y:.1f}")
        shift = (i - 1)*0.006  # Side by side, or the error bars hide each other.
        loss.series([(float(r["cache_prior"]) + shift, float(r["loss_change"]),
                      float(r["loss_change"]) - float(r["two_standard_errors"]),
                      float(r["loss_change"]) + float(r["two_standard_errors"])) for r in mine if float(r["cache_prior"])],
                    color, text + ": {y:+.4f}")
    f.save()


def chat():
    f = Figure("chat", 760, 380, "Waiting for an answer in a chat",
               "Seconds before the first visible word, thinking capped at 40 tokens. Median of 3 runs, line from lowest to highest.")
    p = Panel(f, (60, 104, 480, 210), (0.8, 4.2), (0, 10), (1, 2, 3, 4), (0, 2, 4, 6, 8, 10), "Message in the conversation", "Seconds")
    for version, color in (("MoEShift", GRAY), ("MoEMetal", BLUE), ("MoEMetal, read-ahead", AQUA)):
        data = rows("chat.csv", experiment="own settings, prompts read ahead", version=version)
        if not data:
            return
        points = [(m, *spread(r["first_visible_word_s"] for r in data if r["message"] == str(m))) for m in (1, 2, 3, 4)]
        p.series(points, color, version + ", message {x:g}: {y:.2f} s")
        f.text(p.px(4) + 14, p.py(points[-1][1]) + 4, f"{points[-1][1]:.1f} s  {version}")
    f.save()


def reading(name="reading", title="Reading a prompt while the GPU computes", after="Likely experts read ahead", scale=42.0):
    """Two bars per length of prompt: before and after."""
    data = rows(f"{name}.csv")
    if not data:
        return
    lengths = sorted({int(r["prompt_tokens"]) for r in data})
    f = Figure(name, 760, 112 + 52*len(lengths), title,
               "Seconds to read a prompt with an empty cache. Mean of three texts, one launch each, line from lowest to highest.")
    f.legend(24, 82, [(GRAY, "Before"), (BLUE, after)])
    left = 130
    for i, length in enumerate(lengths):
        y, means, end = 100 + 52*i, [], 0
        f.text(left - 12, y + 24, f"{length:,} tokens", anchor="end")
        for j, (ahead, color) in enumerate((("0", GRAY), ("1", BLUE))):
            values = [float(r["seconds"]) for r in data if int(r["prompt_tokens"]) == length and r["changed"] == ahead]
            means.append(statistics.mean(values))
            end = max(end, max(values))
            f.bar(left, y + 20*j, means[-1]*scale, 18, color, ", ".join(f"{v:.2f} s" for v in values))
            f.line(left + min(values)*scale, y + 20*j + 9, left + max(values)*scale, y + 20*j + 9, INK, 1.5)
        f.text(left + end*scale + 14, y + 24, f"{means[0]:.1f} → {means[1]:.1f} s, {100*(means[1]/means[0] - 1):+.0f}%".replace("-", "−"), weight=600)
    f.line(left, 94, left, 100 + 52*len(lengths) - 8, MUTED)
    f.save()


def reading_table(name, after):
    data = rows(f"{name}.csv")
    print(f"\n{name}\n\n| Tokens | Before | {after} | Change, by text | Next 40 tokens | Experts read |\n|---:|---:|---:|---:|---:|---:|")
    for length in sorted({int(r["prompt_tokens"]) for r in data}):
        old, new = ({r["text"]: r for r in data if int(r["prompt_tokens"]) == length and r["changed"] == a} for a in "01")
        changes = [100*(float(new[t]["seconds"])/float(old[t]["seconds"]) - 1) for t in old]
        error = statistics.stdev(changes)/len(changes)**.5
        mean = lambda side, column: statistics.mean(float(r[column]) for r in side.values())
        print(f"| {length:,} | {mean(old, 'seconds'):.2f} s | {mean(new, 'seconds'):.2f} s | {statistics.mean(changes):+.1f} ± {error:.1f}% | "
              f"{mean(old, 'next_40_tokens_s'):.2f} → {mean(new, 'next_40_tokens_s'):.2f} s | {mean(new, 'experts'):,.0f} |")


def median(selection, column, scale=1.0):
    return statistics.median(float(r[column]) for r in selection)/scale


def speed_table(experiment, steps):
    data = rows("speed.csv", experiment=experiment)
    if not data:
        return
    print(f"\n{experiment}\n\n| Version | Tokens/s | Range | Runs | First token | Read from SSD | Engine | Wired on the Mac | Same text |\n"
          "|---|---:|---:|---:|---:|---:|---:|---:|---|")
    # Compared with the first version of the series.
    texts = {r["text_sha256"] for r in next(filter(None, (step(data, key) for key, _ in steps)))}
    for key, label in steps:
        runs = step(data, key)
        if not runs:
            continue
        middle, low, high = spread(r["tokens_per_s"] for r in runs)
        same = {r["text_sha256"] for r in runs} == texts
        print(f"| {label} | {middle:.1f} | {low:.1f}–{high:.1f} | {len(runs)} | {median(runs, 'first_token_s'):.1f} s | "
              f"{median(runs, 'read_MiB', 1024):.0f} GiB | {median(runs, 'peak_engine_MiB', 1024):.1f} GiB | {median(runs, 'peak_wired_MiB', 1024):.1f} GiB | {'yes' if same else 'no'} |")


def tables():
    speed_table("ablation", STEPS)
    for experiment, steps in SERIES:
        speed_table(experiment, steps)
    print("\n| Text | Tokens | Prior | Tokens/s | Change in log loss | KL | Same first choice |\n|---|---:|---:|---:|---:|---:|---:|")
    for r in rows("quality.csv", series="final"):
        change = f"{float(r['loss_change']):+.4f} ± {float(r['two_standard_errors']):.4f}"
        exact = r["cache_prior"] == "0"
        print(f"| {r['text']} | {r['tokens']} | {r['cache_prior']} | {1000/float(r['ms_per_token']):.1f} | "
              + (f"reference, {float(r['loss']):.3f} | | |" if exact else
                 f"{change} | {float(r['kl']):.4f} | {float(r['same_first_choice_percent']):.1f}% |"))
    for experiment in ("own settings", "own settings, file cache", "own settings, final", "own settings, lent experts",
                       "own settings, prompts read ahead"):
        print(f"\n{experiment}\n\n| Message | MoEShift | MoEMetal | MoEMetal, read-ahead | Speeds |\n|---|---:|---:|---:|---|")
        chats = rows("chat.csv", experiment=experiment)
        for message in ("1", "2", "3", "4") if chats else ():
            groups = [[r for r in chats if r["version"] == v and r["message"] == message]
                      for v in ("MoEShift", "MoEMetal", "MoEMetal, read-ahead")]
            print(f"| {message} | " + " | ".join(f"{median(g, 'first_token_s'):.2f} s" for g in groups)
                  + " | " + ", ".join(f"{median(g, 'tokens_per_s'):.1f}" for g in groups) + " |")
    reading_table("reading", "Read ahead")
    reading_table("sharing", "Shared")
    for experiment in ("long prompt, own settings", "long prompt, file cache", "long prompt, final", "long prompt, lent experts",
                       "long prompt, prompts read ahead"):
        print(f"\n{experiment}\n\n| Engine | Tokens/s | Range | First token | Peak memory |\n|---|---:|---:|---:|---:|")
        data = rows("speed.csv", experiment=experiment)
        for engine in dict.fromkeys(r["engine"] for r in data):
            runs = [r for r in data if r["engine"] == engine]
            middle, low, high = spread(r["tokens_per_s"] for r in runs)
            print(f"| {engine} | {middle:.1f} | {low:.1f}–{high:.1f} | {median(runs, 'first_token_s'):.1f} s | {median(runs, 'peak_engine_MiB', 1024):.1f} GiB |")


if __name__ == "__main__":
    if sys.argv[1:] == ["--tables"]:
        tables()
        sys.exit()
    for draw in (final, ablation, prior, chat, reading):
        draw()
    reading("sharing", "Computing a long prompt on the GPU and the CPU", "GPU and CPU together", 22.0)
