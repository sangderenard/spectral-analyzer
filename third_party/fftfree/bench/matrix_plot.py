"""The streaming-matrix chart: ns per point per log2(points) per band, one panel per band count.
Solid lines: each library's best thread count per cell; dashed: 1 thread (per core). Cells whose round trip
fails (relative error > 1e-4) are excluded and counted.
usage: python matrix_plot.py --out chart.png --precision c64 --files a.jsonl b.jsonl ... [--reference-lib fftfreebatched]
                             [--title "..."] [--notes "Head|body" ...]
Rows without a "precision" field are complex64 runs."""
import argparse, collections, json, math, textwrap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--precision", default="c64")
ap.add_argument("--files", nargs="+", required=True); ap.add_argument("--reference-lib", default=None)
ap.add_argument("--reference-label", default="fftfree before 2026-12-03"); ap.add_argument("--title", default=None)
ap.add_argument("--notes", nargs="*", default=[])
a = ap.parse_args()

rows = [json.loads(l) for f in a.files for l in open(f, encoding="utf-8") if l.startswith("{")]
rows = [r for r in rows if r.get("precision", "c64") == a.precision]
best, best1, wrong = {}, {}, collections.Counter()
for r in rows:
    if r.get("roundtrip_rel_err", 0) > 1e-4: wrong[(r["lib"], r["threads"], r["bands"], r["n"])] += 1; continue
    k = (r["lib"], r["bands"], r["n"]); d = best1 if r["threads"] == 1 else best
    d[k] = min(d.get(k, 1e9), r["seconds"])
for k, v in best1.items():  # GPU rows are recorded at threads=1: they are the library's only configuration
    if k[0].startswith("cufft"): best[k] = min(best.get(k, 1e9), v)
LIBS = [("fftfree", "fftfree", "#257de0"), ("pocketfft", "pocketfft", "#f47230"), ("mkl", "MKL (torch CPU)", "#00b894"),
        ("cufft", "cuFFT, data on GPU", "#6a4ce2"), ("cufft_copy", "cuFFT, with host copies", "#ee7fac")]
elem = "complex128" if a.precision == "c128" else "complex64"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
fig = plt.figure(figsize=(14, 10.4), facecolor="white")
fig.text(0.04, 0.965, a.title or f"FFT core: forward 2D C2C + inverse 2D C2C, {elem}, Ryzen 9 7900X (CPU) and RTX 3060 (GPU)", fontsize=15, weight="bold")
fig.text(0.04, 0.94, "Each library at its fastest correct thread count per cell (fftfree MSVC 8/12/16; pocketfft 8/24; MKL 8/24). Best of 5. Lower is faster.",
         fontsize=9.5, color=INK2)
per = lambda t, b, n: t * 1e9 / (b * n * n * math.log2(n * n))
bandsets = [b for b in (1, 8, 32) if any(k[1] == b for k in best)]; axes = []
for i, b in enumerate(bandsets):
    ax = fig.add_axes([0.06 + i * 0.315, 0.56, 0.27, 0.33], sharey=axes[0] if axes else None); axes.append(ax)
    if a.reference_lib:
        p0 = sorted((n, t) for (l, bb, n), t in best.items() if l == a.reference_lib and bb == b)
        if p0: ax.plot([q[0] for q in p0], [per(q[1], b, q[0]) for q in p0], color="#9c9c9c", lw=1.2, ls=(0, (1, 2)), label=a.reference_label)
    for lib, name, col in LIBS:
        pts = sorted((n, t) for (l, bb, n), t in best.items() if l == lib and bb == b)
        if not pts: continue
        ax.plot([p[0] for p in pts], [per(p[1], b, p[0]) for p in pts], color=col, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=name)
        if lib.startswith("cufft"): continue
        p1 = sorted((n, t) for (l, bb, n), t in best1.items() if l == lib and bb == b)
        if p1: ax.plot([p[0] for p in p1], [per(p[1], b, p[0]) for p in p1], color=col, lw=1.4, ls=(0, (4, 2.5)), marker="o", ms=3.5, mfc="white", mec=col, mew=1.2)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ns = sorted({n for (l, bb, n) in best if bb == b}); ax.set_xticks(ns); ax.set_xticklabels([f"{n}²" for n in ns])
    ax.set_title(f"{b} band{'s' if b > 1 else ''} per call", loc="left", fontsize=12, weight="bold")
    ax.grid(color=GRID, lw=0.8, which="major"); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if i == 0: ax.set_ylabel("ns per point per log2(points), per band")
    ax.set_xlabel("plane size")
h, l = axes[0].get_legend_handles_labels()
h += [Line2D([], [], color=INK2, lw=2), Line2D([], [], color=INK2, lw=1.4, ls=(0, (4, 2.5)))]; l += ["solid: best thread count", "dashed: 1 thread (per core)"]
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.04, 0.505), frameon=False, fontsize=9, ncol=4)
lines = []
for b in bandsets:
    for other, oname in (("pocketfft", "pocketfft"), ("mkl", "MKL")):
        cells = []
        for n in sorted({n for (l, bb, n) in best if bb == b}):
            f, o, f1, o1 = best.get(("fftfree", b, n)), best.get((other, b, n)), best1.get(("fftfree", b, n)), best1.get((other, b, n))
            t = f"{f / o:4.2f}x" if f and o else "  -  "; t1 = f"{f1 / o1:.2f}x" if f1 and o1 else " - "
            cells.append(f"{n}² {t} ({t1})")
        lines.append(f"{b:>2} band{'s' if b > 1 else ' '} vs {oname:9s}: " + "  ".join(cells))
fig.text(0.04, 0.415, "fftfree time ÷ other library, per cell: best threaded (1 thread in brackets)", fontsize=10.5, weight="bold")
fig.text(0.04, 0.398, "\n".join(lines), fontsize=8.6, family="monospace", va="top")
y = 0.255
for line in a.notes:
    head, body = line.split("|", 1); wrapped = textwrap.fill(body, 160)
    fig.text(0.04, y, head, fontsize=10, weight="bold", va="top"); fig.text(0.19, y, wrapped, fontsize=9.2, va="top")
    y -= 0.028 + 0.013 * wrapped.count("\n")
print("excluded (round trip failed):", dict(wrong))
fig.savefig(a.out, dpi=150, bbox_inches="tight", pad_inches=0.3)
