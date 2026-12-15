"""Figure hasil eksperimen, dua versi: 1 kolom (3.4 in) dan 2 kolom (7.0 in).

Font ditetapkan dalam poin cetak dan figsize persis selebar kolom sehingga
saat disisipkan ke jurnal teks tidak menyusut. Judul panjang tidak diletakkan
di dalam gambar (rawan terpotong pada kolom sempit); caption ditulis di
paper/figures.md.

Bar chart memakai sumbu nilai yang di-zoom ke rentang data supaya selisih tipis
(0,0079 vs 0,0081) tetap terlihat; setiap batang diberi label angka eksak.

Output (per field): figures/fig_*_{1col,2col}.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "output", ROOT / "figures"

VARIANTS = {"1col": {"width": 3.4, "fs": 8, "tick": 7, "ann": 6},
            "2col": {"width": 7.0, "fs": 8.5, "tick": 7.5, "ann": 7}}
COLORS = ["#2F5D8A", "#C25E42", "#4E8B57", "#7A5A9E", "#B5872B"]


def setup(v):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": v["fs"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.4,
        "figure.dpi": 300, "savefig.dpi": 300,
        "xtick.labelsize": v["tick"], "ytick.labelsize": v["tick"],
        "axes.labelsize": v["fs"], "axes.titlesize": v["fs"],
        "legend.fontsize": v["ann"],
    })


def new_fig(v, h, nrows=1, ncols=1, **kw):
    return plt.subplots(nrows, ncols, figsize=(v["width"], h), layout="constrained", **kw)


def save(fig, name, variant):
    fig.savefig(FIG / f"{name}_{variant}.png")
    plt.close(fig)


def load(field):
    with open(OUT / f"results_{field}.json", encoding="utf-8") as f:
        return json.load(f)


def bm25_rows(data, preprocess="basic"):
    return [r for r in data["results"]
            if r["method"] == "BM25" and r["preprocess"] == preprocess]


def _few_ticks(ax, axis, lo, hi, n=3):
    """Tick sumbu nilai: maksimal n tick, format 4 desimal, tanpa tumpang tindih."""
    ticks = np.linspace(lo, hi, n)
    labels = [f"{t:.4f}" for t in ticks]
    if axis == "x":
        ax.set_xticks(ticks, labels, fontsize=5.5)
    else:
        ax.set_yticks(ticks, labels, fontsize=5.5)


def zoomed_bar(ax, positions, values, colors, fs=6, horizontal=False):
    """Bar dengan sumbu nilai di-zoom ke rentang data + label angka eksak."""
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.45 if hi > lo else max(abs(hi) * 0.1, 1e-9)
    base = lo - pad
    if horizontal:
        bars = ax.barh(positions, [v - base for v in values], color=colors, height=0.62,
                       left=base)
        ax.set_xlim(base, hi + pad)
        _few_ticks(ax, "x", base, hi + pad)
        for bar, val in zip(bars, values):
            ax.text(val, bar.get_y() + bar.get_height() / 2, f" {val:.4f}",
                    va="center", fontsize=fs)
    else:
        bars = ax.bar(positions, [v - base for v in values], color=colors, width=0.6,
                      bottom=base)
        ax.set_ylim(base, hi + pad)
        _few_ticks(ax, "y", base, hi + pad)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.4f}",
                    ha="center", va="bottom", fontsize=fs)


# ---------------------------------------------------------------- figures

def fig_sens_k1(data, field, variant):
    v = VARIANTS[variant]
    setup(v)
    rows = bm25_rows(data)
    bs = sorted({r["b"] for r in rows})
    k1s = sorted({r["k1"] for r in rows})
    fig, ax = new_fig(v, 2.6)
    for c, b in zip(COLORS, bs):
        y = [next(r["ndcg10"] for r in rows if r["b"] == b and r["k1"] == k) for k in k1s]
        ax.plot(k1s, y, marker="o", ms=3, color=c, lw=1.2, label=f"b = {b:g}")
    ax.set_xticks(k1s, [f"{k:g}" for k in k1s])
    ax.set_xlabel(r"$k_1$")
    ax.set_ylabel("nDCG@10")
    if variant == "1col":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
                  frameon=False, handlelength=1.2, columnspacing=1.0)
    else:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5,
                  frameon=False, handlelength=1.2, columnspacing=1.4)
    save(fig, "fig_sens_k1", variant)


def fig_sens_b(data, field, variant):
    v = VARIANTS[variant]
    setup(v)
    rows = bm25_rows(data)
    k1s = sorted({r["k1"] for r in rows})
    bs = sorted({r["b"] for r in rows})
    fig, ax = new_fig(v, 2.6)
    for c, k in zip(COLORS, k1s):
        y = [next(r["ndcg10"] for r in rows if r["b"] == b and r["k1"] == k) for b in bs]
        ax.plot(bs, y, marker="s", ms=3, color=c, lw=1.2, label=rf"$k_1$ = {k:g}")
    ax.set_xticks(bs, [f"{b:g}" for b in bs])
    ax.set_xlabel(r"$b$")
    ax.set_ylabel("nDCG@10")
    if variant == "1col":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
                  frameon=False, handlelength=1.2, columnspacing=1.0)
    else:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5,
                  frameon=False, handlelength=1.2, columnspacing=1.4)
    save(fig, "fig_sens_b", variant)


def fig_heatmap(data, field, variant):
    v = VARIANTS[variant]
    setup(v)
    rows = bm25_rows(data)
    k1s = sorted({r["k1"] for r in rows})
    bs = sorted({r["b"] for r in rows})
    M = np.array([[next(r["ndcg10"] for r in rows if r["b"] == b and r["k1"] == k)
                   for b in bs] for k in k1s])
    fig, ax = new_fig(v, 2.5 if variant == "1col" else 2.9)
    im = ax.imshow(M, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(bs)), [f"{b:g}" for b in bs])
    ax.set_yticks(range(len(k1s)), [f"{k:g}" for k in k1s])
    ax.set_xlabel(r"$b$")
    ax.set_ylabel(r"$k_1$")
    ax.grid(False)
    span = M.max() - M.min()
    for i in range(len(k1s)):
        for j in range(len(bs)):
            val = M[i, j]
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=v["ann"],
                    color="white" if val > M.min() + 0.7 * span else "#1a1a1a")
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label("nDCG@10", fontsize=v["tick"])
    cb.ax.tick_params(labelsize=v["ann"])
    save(fig, "fig_heatmap", variant)


def fig_preprocess(data, field, variant):
    v = VARIANTS[variant]
    setup(v)
    rows = [r for r in data["results"] if r["method"] == "BM25"]
    names = [("basic", "dasar"), ("stopword", "stopword"),
             ("stemming", "stemming"), ("stopword+stemming", "stop+stem")]
    best = []
    for key, label in names:
        sub = [r for r in rows if r["preprocess"] == key]
        b = max(sub, key=lambda r: r["ndcg10"])
        best.append((label, b["map"], b["ndcg10"]))
    labels = [x[0] for x in best]

    if variant == "1col":
        fig, axes = new_fig(v, 2.9, 1, 2)
        for ax, idx, title in [(axes[0], 1, "MAP"), (axes[1], 2, "nDCG@10")]:
            vals = [x[idx] for x in best]
            zoomed_bar(ax, range(len(best)), vals, COLORS[:len(best)], fs=v["ann"],
                       horizontal=True)
            ax.set_yticks(range(len(best)), labels)
            ax.invert_yaxis()
            ax.set_ylabel(title, fontsize=v["fs"])
            ax.grid(axis="y", visible=False)
    else:
        fig, axes = new_fig(v, 2.5, 1, 2)
        for ax, idx, title in [(axes[0], 1, "MAP"), (axes[1], 2, "nDCG@10")]:
            vals = [x[idx] for x in best]
            zoomed_bar(ax, range(len(best)), vals, COLORS[:len(best)], fs=v["ann"])
            ax.set_xticks(range(len(best)), labels)
            ax.set_title(title, fontsize=v["ann"], pad=3)
            ax.grid(axis="x", visible=False)
    save(fig, "fig_preprocess", variant)


def fig_baseline(data, field, variant):
    v = VARIANTS[variant]
    setup(v)
    rows = [r for r in data["results"] if r["method"] == "BM25"]
    best = max(rows, key=lambda r: r["ndcg10"])
    default = next(r for r in rows if r["k1"] == 1.2 and r["b"] == 0.75
                   and r["preprocess"] == best["preprocess"])
    tfidf = next(r for r in data["results"] if r["method"] == "TF-IDF cosine")
    series = [("default", default, "#9AA5B1"), ("optimal", best, COLORS[0]),
              ("TF-IDF", tfidf, COLORS[1])]
    metrics = [("map", "MAP"), ("ndcg10", "nDCG@10"),
               ("mrr10", "MRR@10"), ("recall100", "Recall@100")]

    nrows, ncols, h = (4, 1, 4.6) if variant == "1col" else (2, 2, 3.0)
    fig, axes = new_fig(v, h, nrows, ncols)
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = [r[key] for _, r, _ in series]
        zoomed_bar(ax, range(3), vals, [c for _, _, c in series], fs=v["ann"])
        ax.set_ylabel(title, fontsize=v["fs"])
        ax.set_xticks(range(3), [n for n, _, _ in series])
        ax.grid(axis="x", visible=False)
    save(fig, "fig_baseline", variant)


def main(fields):
    FIG.mkdir(exist_ok=True)
    for field in fields:
        data = load(field)
        for variant in VARIANTS:
            fig_sens_k1(data, field, variant)
            fig_sens_b(data, field, variant)
            fig_heatmap(data, field, variant)
            fig_preprocess(data, field, variant)
            fig_baseline(data, field, variant)
        print(f"figures {field}: 1col + 2col OK")


if __name__ == "__main__":
    main(sys.argv[1:] or ["tafsir_tahlili"])
