"""Compare recordings of forced-decode: python3 benchmarks/compare-forced.py exact.bin other.bin ...

Loss is on the text itself; KL compares the 256 best candidates of the first recording."""
import math, statistics, struct, sys

TOP = 256
ROW = struct.Struct(f"<2f{TOP}i{TOP}f")


def load(path):
    with open(path, "rb") as f:
        rows = [ROW.unpack(chunk) for chunk in iter(lambda: f.read(ROW.size), b"")]
    return [(r[0], r[1], r[2:2 + TOP], r[2 + TOP:]) for r in rows]


exact = load(sys.argv[1])
print(f"{sys.argv[1]}: perplexity {math.exp(statistics.fmean(r[0] for r in exact)):.3f}, "
      f"{statistics.fmean(r[1] for r in exact[32:]):.1f} ms per token")
for path in sys.argv[2:]:
    other = load(path)
    assert len(other) == len(exact), "recordings of different lengths"
    kl = []
    for a, b in zip(exact, other):
        found = dict(zip(b[2], b[3]))
        kl.append(sum(math.exp(p)*(p - found.get(i, b[3][-1])) for i, p in zip(a[2], a[3])))
    delta = [b[0] - a[0] for a, b in zip(exact, other)]
    blocks = [statistics.fmean(delta[i:i + 25]) for i in range(0, len(delta) - 24, 25)]
    error = 2*statistics.stdev(blocks)/math.sqrt(len(blocks))
    same = statistics.fmean(a[2][0] == b[2][0] for a, b in zip(exact, other))
    print(f"{path}: {statistics.fmean(r[1] for r in other[32:]):.1f} ms per token, "
          f"loss {statistics.fmean(delta):+.4f} ± {error:.4f}, KL {statistics.fmean(kl):.4f}, "
          f"same first choice {100*same:.1f}%")
