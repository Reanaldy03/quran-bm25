"""Analisis kesalahan: kenapa query gagal menemukan ayat target di top-10.

Kategori (untuk query yang gold doc-nya tidak masuk top-10):
  no_overlap  tidak ada token query yang muncul di field ayat target
  low_rank    ada overlap, tapi target tetap di luar top-10

Output: output/error_analysis_<field>.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BM25, build_vocab, make_processor, sparse_query_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
CHUNK = 512


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    field = sys.argv[1] if len(sys.argv) > 1 else "tafsir_tahlili"
    with open(OUT / f"results_{field}.json", encoding="utf-8") as f:
        data = json.load(f)
    best = max((r for r in data["results"] if r["method"] == "BM25"), key=lambda r: r["ndcg10"])

    corpus = load_jsonl(ROOT / "data/processed/corpus.jsonl")
    queries = load_jsonl(ROOT / "data/processed/queries.jsonl")

    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    stemmer = StemmerFactory().create_stemmer()
    stopwords = set(StopWordRemoverFactory().get_stop_words())
    pconf = best["preprocess"]
    proc = make_processor(stemmer, stopwords,
                          use_stopword="stopword" in pconf, use_stemming="stemming" in pconf)

    docs = [proc(d[field]) for d in corpus]
    tok_q = [proc(q["query"]) for q in queries]
    vocab = build_vocab(tok_q)
    Q = sparse_query_matrix(tok_q, vocab)
    W = BM25(docs, vocab, k1=best["k1"], b=best["b"]).weight_matrix()

    gold_ids = np.array([q["doc_id"] for q in queries])
    doc_sets = [set(d) for d in docs]
    gold_index = {d["doc_id"]: i for i, d in enumerate(corpus)}

    top10_rank = np.full(len(queries), 10**9, dtype=np.int64)
    for s in range(0, Q.shape[0], CHUNK):
        S = (Q[s:s + CHUNK] @ W).toarray()
        g = gold_ids[s:s + CHUNK]
        gs = S[np.arange(len(S)), g][:, None]
        top10_rank[s:s + CHUNK] = 1 + (S > gs).sum(axis=1)

    cats = Counter()
    per_template = defaultdict(Counter)
    totals = Counter()
    overlaps = []
    examples = []

    for q, rank in zip(queries, top10_rank):
        tmpl = q["template"]
        if tmpl in ("Tafsirkan", "Terjemahkan"):
            tmpl += " (surah/ayat)" if "surah" in q["query"].lower() else " (ayat arab)"
        totals[tmpl] += 1
        if rank <= 10:
            cats["hit@10"] += 1
            per_template[tmpl]["hit@10"] += 1
            overlaps.append(1.0)
            continue
        qs = set(proc(q["query"]))
        overlap = len(qs & doc_sets[gold_index[q["doc_id"]]]) / max(len(qs), 1)
        overlaps.append(overlap)
        cat = "no_overlap" if overlap == 0 else "low_rank"
        cats[cat] += 1
        per_template[tmpl][cat] += 1
        if len(examples) < 10 and cat == "low_rank":
            examples.append({"query": q["query"], "gold_doc": q["doc_id"],
                             "rank": int(rank), "overlap": round(overlap, 3),
                             "template": q["template"]})

    summary = {
        "field": field,
        "best_config": {k: best[k] for k in ("preprocess", "k1", "b", "ndcg10", "map", "mrr10")},
        "categories": dict(cats),
        "n_queries": len(queries),
        "mean_token_overlap_with_gold": float(np.mean(overlaps)),
        "per_template": {t: {"total": totals[t], **dict(c)} for t, c in per_template.items()},
        "examples": examples,
    }
    with open(OUT / f"error_analysis_{field}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("categories", "n_queries",
                                             "mean_token_overlap_with_gold")},
                     ensure_ascii=False, indent=1))
    for t, c in per_template.items():
        print(f"  {t!r}: {dict(c)} / {totals[t]}")


if __name__ == "__main__":
    main()
