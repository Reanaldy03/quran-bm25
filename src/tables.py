"""Tabel siap-tempel untuk paper, dari output/results_<field>.json.

Output:
  output/tables_<field>.md   tabel markdown (grid k1 x b, praproses, baseline)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def load(field):
    with open(OUT / f"results_{field}.json", encoding="utf-8") as f:
        return json.load(f)


def main():
    field = sys.argv[1] if len(sys.argv) > 1 else "tafsir_tahlili"
    data = load(field)
    rows = data["results"]
    bm25 = [r for r in rows if r["method"] == "BM25"]
    basic = [r for r in bm25 if r["preprocess"] == "basic"]
    k1s = sorted({r["k1"] for r in basic})
    bs = sorted({r["b"] for r in basic})

    lines = [f"# Tabel hasil ({field})", "",
             f"Korpus: {data['n_docs']} ayat · Query: {data['n_queries']} · "
             f"Wilcoxon optimal vs default: p = {data['wilcoxon_best_vs_default']['p']:.3g}", ""]

    # Tabel grid k1 x b (praproses dasar), nDCG@10
    lines += ["## Tabel grid nDCG@10 (praproses dasar)", "",
              "| k1 \\ b | " + " | ".join(f"{b:g}" for b in bs) + " |",
              "|---|" + "---|" * len(bs)]
    for k in k1s:
        cells = []
        for b in bs:
            r = next(x for x in basic if x["k1"] == k and x["b"] == b)
            cells.append(f'{r["ndcg10"]:.4f}')
        lines.append(f"| {k:g} | " + " | ".join(cells) + " |")

    # Tabel praproses (konfigurasi terbaik per praproses)
    lines += ["", "## Tabel efek praproses (konfigurasi terbaik per praproses)", "",
              "| Praproses | k1 | b | MAP | nDCG@10 | MRR@10 | Recall@100 |",
              "|---|---|---|---|---|---|---|"]
    for p in ["basic", "stopword", "stemming", "stopword+stemming"]:
        sub = [r for r in bm25 if r["preprocess"] == p]
        if not sub:
            continue
        r = max(sub, key=lambda x: x["ndcg10"])
        lines.append(f'| {p} | {r["k1"]:g} | {r["b"]:g} | {r["map"]:.4f} | '
                     f'{r["ndcg10"]:.4f} | {r["mrr10"]:.4f} | {r["recall100"]:.4f} |')

    # Tabel baseline
    tfidf = next(r for r in rows if r["method"] == "TF-IDF cosine")
    best = max(bm25, key=lambda r: r["ndcg10"])
    default = next(r for r in bm25 if r["k1"] == 1.2 and r["b"] == 0.75
                   and r["preprocess"] == best["preprocess"])
    lines += ["", "## Tabel baseline", "",
              "| Konfigurasi | MAP | nDCG@10 | MRR@10 | Recall@100 |",
              "|---|---|---|---|---|"]
    for name, r in [("BM25 default (1.2, 0.75)", default),
                    (f'BM25 optimal ({best["k1"]:g}, {best["b"]:g}, {best["preprocess"]})', best),
                    ("TF-IDF cosine", tfidf)]:
        lines.append(f'| {name} | {r["map"]:.4f} | {r["ndcg10"]:.4f} | '
                     f'{r["mrr10"]:.4f} | {r["recall100"]:.4f} |')

    md = "\n".join(lines) + "\n"
    (OUT / f"tables_{field}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
