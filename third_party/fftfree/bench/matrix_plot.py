import json, sys, math, collections, textwrap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.startswith("{")]
single = [json.loads(l) for l in open(src.replace("matrix.jsonl", "single.jsonl"), encoding="utf-8") if l.startswith("{")]
new_ff = [json.loads(l) for l in open(src.replace("matrix.jsonl", "fftfree_v4.jsonl"), encoding="utf-8") if l.startswith("{")]
rows += [r for r in new_ff if r["threads"] > 1]; single += [r for r in new_ff if r["threads"] == 1]
best1 = {}
for r in single:
    if r.get("roundtrip_rel_err", 0) > 1e-4: continue
    k = (r["lib"], r["bands"], r["n"]); best1[k] = min(best1.get(k, 1e9), r["seconds"])
LIBS = [("fftfree", "fftfree (tonight)", "#257de0"), ("pocketfft", "pocketfft", "#f47230"), ("mkl", "MKL (torch CPU)", "#00b894"),
        ("cufft", "cuFFT, data on GPU", "#6a4ce2"), ("cufft_copy", "cuFFT, with host copies", "#ee7fac")]
best, how, wrong = {}, {}, collections.Counter()
for r in rows:
    if r.get("roundtrip_rel_err", 0) > 1e-4: wrong[(r["lib"], r["build"], r["threads"])] += 1; continue
    k = (r["lib"], r["bands"], r["n"])
    if r["seconds"] < best.get(k, 1e9): best[k] = r["seconds"]; how[k] = f'{r["build"]}/{r["threads"]}t'
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
fig = plt.figure(figsize=(14, 10.4), facecolor="white")
fig.text(0.04, 0.965, "FFT core: forward 2D C2C + inverse 2D C2C, complex64, Ryzen 9 7900X (CPU) and RTX 3060 (GPU)", fontsize=15, weight="bold")
fig.text(0.04, 0.94, "Each library at its fastest correct build and thread count per cell (fftfree MSVC, 8/12/16 threads; pocketfft MSVC/clang x 8/24; MKL 8/24). Best of 5. Lower is faster.",
         fontsize=9.5, color=INK2)
bandsets = [1, 8, 32]; axes = []
for i, b in enumerate(bandsets):
    ax = fig.add_axes([0.06 + i * 0.315, 0.56, 0.27, 0.33], sharey=axes[0] if axes else None); axes.append(ax)
    for lib, name, col, lw, ls in (("fftfreebatched", "fftfree before tonight", "#9c9c9c", 1.2, (0, (1, 2))),):
        p0 = sorted((n, best[(lib, b, n)]) for (l, bb, n) in best if l == lib and bb == b)
        if p0:
            ax.plot([q[0] for q in p0], [q[1] * 1e9 / (b * q[0] * q[0] * math.log2(q[0] * q[0])) for q in p0],
                    color=col, lw=lw, ls=ls, label=name)
    for lib, name, col in LIBS:
        pts = sorted((n, best[(lib, b, n)]) for (l, bb, n) in best if l == lib and bb == b)
        if not pts: continue
        xs = [p[0] for p in pts]; ys = [p[1] * 1e9 / (b * p[0] * p[0] * math.log2(p[0] * p[0])) for p in pts]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=name)
        p1 = sorted((n, best1[(lib, b, n)]) for (l, bb, n) in best1 if l == lib and bb == b)
        if p1:
            ax.plot([p[0] for p in p1], [p[1] * 1e9 / (b * p[0] * p[0] * math.log2(p[0] * p[0])) for p in p1],
                    color=col, lw=1.4, ls=(0, (4, 2.5)), marker="o", ms=3.5, mfc="white", mec=col, mew=1.2)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ns = sorted({n for (l, bb, n) in best if bb == b}); ax.set_xticks(ns); ax.set_xticklabels([f"{n}\u00b2" for n in ns])
    ax.set_title(f"{b} band{'s' if b > 1 else ''} per call", loc="left", fontsize=12, weight="bold")
    ax.grid(color=GRID, lw=0.8, which="major"); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if i == 0: ax.set_ylabel("ns per point per log2(points), per band")
    ax.set_xlabel("plane size")
from matplotlib.lines import Line2D
h, l = axes[0].get_legend_handles_labels()
h += [Line2D([], [], color=INK2, lw=2), Line2D([], [], color=INK2, lw=1.4, ls=(0, (4, 2.5)))]; l += ["solid: best thread count", "dashed: 1 thread (per core)"]
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.04, 0.505), frameon=False, fontsize=9, ncol=4)
# ratio table: fftfree / fastest other CPU, and the configs that won
lines = []
for b in bandsets:
    for other, oname in (("pocketfft", "pocketfft"), ("mkl", "MKL")):
        cells = []
        for n in sorted({n for (l, bb, n) in best if bb == b}):
            f = best.get(("fftfree", b, n)); o = best.get((other, b, n))
            f1 = best1.get(("fftfree", b, n)); o1 = best1.get((other, b, n))
            cells.append(f"{n}² {f / o:4.2f}x ({f1 / o1:.2f}x)")
        lines.append(f"{b:>2} band{'s' if b > 1 else ' '} vs {oname:9s}: " + "  ".join(cells))
fig.text(0.04, 0.415, "fftfree (tonight) time ÷ other library, per cell: best threaded (1 thread in brackets)", fontsize=10.5, weight="bold")
fig.text(0.04, 0.398, chr(10).join(lines), fontsize=8.6, family="monospace", va="top")
wins = collections.Counter(how[k] for k in how if k[0] == "fftfreebatched"); pwins = collections.Counter(how[k] for k in how if k[0] == "pocketfft")
notes = sys.argv[3:]  # verdict lines supplied after the data is read
y = 0.255
for line in notes:
    head, body = line.split("|", 1); body = body.replace('\u00b2', '²'); wrapped = textwrap.fill(body, 160)
    fig.text(0.04, y, head, fontsize=10, weight="bold", va="top"); fig.text(0.19, y, wrapped, fontsize=9.2, va="top")
    y -= 0.028 + 0.013 * wrapped.count("\n")
print("fftfree winning configs", dict(wins)); print("pocketfft winning configs", dict(pwins)); print("excluded wrong", dict(wrong))
fig.savefig(out, dpi=150)
