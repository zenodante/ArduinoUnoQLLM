"""Compare lossless layouts for the last 20 FFNs and full output head only."""
import argparse
import csv
import itertools
import math
from pathlib import Path

# (matrix multiplicity, K, benchmark rows, legal element widths)
SHAPES = {
    "gate": (40, 1536, 12288, (4, 8)),  # gate and up have identical shapes
    "down": (20, 12288, 1536, (4, 8)),
    "head": (16, 1536, 16384, (6, 8, 16)),  # 16 tiles per full projection
}
PANEL_BYTES = {"gate": {4: 72, 8: 136}, "down": {4: 72, 8: 136},
               "head": {6: 840, 8: 1096, 16: 2056}}


def load(path):
    timings, sizes, counts = {}, {}, set()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            name = row["shape"]
            copies, k, rows, widths = SHAPES[name]
            b, m = int(row["storage_bits"]), int(row["positions"])
            key = name, b, m
            t = float(row["median_ms"])
            nbytes = int(row["panel_bytes"])
            panels = rows // 4 * (k // (256 if name == "head" else 32))
            if (key in timings or b not in widths or m not in (1, 2, 3)
                    or int(row["k"]) != k or int(row["rows"]) != rows
                    or nbytes != panels * PANEL_BYTES[name][b] or not math.isfinite(t) or t <= 0):
                raise ValueError(f"{path}: invalid or duplicate sample {key}")
            counts.add(int(row["threads"]))
            timings[key] = copies * t
            sizes[name, b] = copies * nbytes / (1 << 20)
    if len(timings) != 21 or len(counts) != 1 or not counts <= {1, 2, 3, 4}:
        raise ValueError(f"{path}: expected a complete 21-row run at one thread count")
    return timings, sizes, counts.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="+", type=Path)
    p.add_argument("--extra-mib", type=float, default=0, help="additional hot weights allowed")
    args = p.parse_args()
    if not math.isfinite(args.extra_mib) or args.extra_mib < 0:
        p.error("expected a non-negative memory budget")
    print("Partial projection estimates ONLY. Ratios exclude all other work and drafting.")
    print("file  threads  gate/down/head  extra_MiB  T1_ms  T2_ms  T3_ms  T2/T1  T3/T1")
    for path in args.csv:
        times, sizes, n = load(path)
        rows = []
        for bits in itertools.product(*(v[3] for v in SHAPES.values())):
            fmt = list(zip(SHAPES, bits))
            extra = sum(sizes[x] for x in fmt) - 922.5
            if extra <= args.extra_mib:
                costs = [sum(times[name, b, m] for name, b in fmt) for m in (1, 2, 3)]
                rows.append((*costs, extra, bits))
        for a, b, c, extra, bits in sorted(rows):
            layout = "/".join(map(str, bits))
            print(f"{path.name}  {n}  {layout}  {extra:.0f}  {a:.2f}  {b:.2f}  "
                  f"{c:.2f}  {b/a:.3f}  {c/a:.3f}")


if __name__ == "__main__":
    main()
