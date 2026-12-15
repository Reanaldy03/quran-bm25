"""Eksperimen utama: sweep k1 x b, variasi preprocessing, baseline TF-IDF.

Praproses dokumen/query dilakukan SEKALI per konfigurasi preprocessing, lalu
sweep k1 x b hanya menghitung ulang bobot. Skor dihitung sparse (Q @ W).

Output: output/results_<field>.json + .csv

Contoh:
  python src/experiment.py --field tafsir_tahlili
  python src/experiment.py --field all --out results_all
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BM25, TfidfCosine, build_vocab, evaluate,  # noqa: E402
                    make_processor, ranks_for_model, sparse_query_matrix)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

K1_GRID = [0.9, 1.2, 1.5, 2.0]
B_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="tafsir_tahlili",
                    choices=["tafsir_tahlili", "tafsir_wajiz", "translation", "all"])
    ap.add_argument("--queries", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    corpus = load_jsonl(ROOT / "data/processed/corpus.jsonl")
    queries = load_jsonl(Path(args.queries) if args.queries
                         else ROOT / "data/processed/queries.jsonl")
    gold_ids = [q["doc_id"] for q in queries]

    def field_text(d):
        if args.field == "all":
            return " ".join([d["translation"], d["tafsir_wajiz"], d["tafsir_tahlili"]])
        return d[args.field]

    texts = [field_text(d) for d in corpus]

    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    stemmer = StemmerFactory().create_stemmer()
    stopwords = set(StopWordRemoverFactory().get_stop_words())

    configs = {
        "basic": dict(use_stopword=False, use_stemming=False),
        "stopword": dict(use_stopword=True, use_stemming=False),
        "stemming": dict(use_stopword=False, use_stemming=True),
        "stopword+stemming": dict(use_stopword=True, use_stemming=True),
    }

    results = []
    t0 = time.time()

    def record(method, pname, k1=None, b=None, ranks=None):
        res = evaluate(ranks)
        results.append({"method": method, "preprocess": pname,
                        "k1": k1, "b": b, **res})

    for pname, pconf in configs.items():
        proc = make_processor(stemmer, stopwords, **pconf)
        tok_docs = [proc(t) for t in texts]
        tok_q = [proc(q["query"]) for q in queries]
        vocab = build_vocab(tok_q)
        Q = sparse_query_matrix(tok_q, vocab)

        if pname == "basic":
            tfidf = TfidfCosine(tok_docs, vocab)
            W = tfidf.weight_matrix()
            Qw = tfidf.query_matrix(Q)
            record("TF-IDF cosine", pname, ranks=ranks_for_model(W, Qw, gold_ids))

        model = BM25(tok_docs, vocab)
        for k1 in K1_GRID:
            for b in B_GRID:
                model.k1, model.b = k1, b
                W = model.weight_matrix()
                record("BM25", pname, k1, b, ranks_for_model(W, Q, gold_ids))
        print(f"[{pname}] selesai ({time.time() - t0:.0f}s)", flush=True)

        # validasi implementasi: 10 kata pertama tiap ayat harus menemukan ayatnya
        if pname == "basic":
            self_q = [proc(" ".join(d["tafsir_tahlili"].split()[:10])) for d in corpus]
            self_vocab = build_vocab(self_q)
            self_Q = sparse_query_matrix(self_q, self_vocab)
            self_W = BM25(tok_docs, self_vocab, k1=1.2, b=0.75).weight_matrix()
            self_ranks = ranks_for_model(self_W, self_Q, list(range(len(corpus))))
            self_check = {"top1": float((self_ranks == 1).mean()),
                          "top10": float((self_ranks <= 10).mean()),
                          "median_rank": float(np.median(self_ranks))}
            print(f"self-retrieval check: {self_check}", flush=True)

    best = max((r for r in results if r["method"] == "BM25"), key=lambda r: r["ndcg10"])
    default = next(r for r in results if r["method"] == "BM25" and r["k1"] == 1.2
                   and r["b"] == 0.75 and r["preprocess"] == best["preprocess"])
    stat, p = wilcoxon(np.array(best["ap_per_query"]), np.array(default["ap_per_query"]))
    print(f"terbaik: {best['preprocess']} k1={best['k1']} b={best['b']} "
          f"ndcg10={best['ndcg10']:.4f}")
    print(f"default: ndcg10={default['ndcg10']:.4f}; Wilcoxon AP p={p:.4g} (stat={stat:.1f})")

    OUT.mkdir(exist_ok=True)
    tag = args.out or f"results_{args.field}"
    with open(OUT / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump({"field": args.field, "n_docs": len(corpus), "n_queries": len(queries),
                   "wilcoxon_best_vs_default": {"p": float(p), "stat": float(stat)},
                   "self_retrieval_check": self_check,
                   "results": results}, f, ensure_ascii=False, indent=1)
    with open(OUT / f"{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "preprocess", "k1", "b", "map", "ndcg10", "mrr10", "recall100"])
        for r in results:
            w.writerow([r["method"], r["preprocess"], r["k1"], r["b"],
                        f'{r["map"]:.4f}', f'{r["ndcg10"]:.4f}',
                        f'{r["mrr10"]:.4f}', f'{r["recall100"]:.4f}'])
    print(f"tersimpan: output/{tag}.json, output/{tag}.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
