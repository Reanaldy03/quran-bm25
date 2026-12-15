"""Performa BM25 per tipe query (mengandung teks Arab atau tidak).

Query yang menyertakan teks Arab menguji pencocokan leksikal langsung;
query yang hanya berisi instruksi Latin menguji kemampuan menemukan ayat
dari istilah tafsir saja.

Output: output/query_type_<field>.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BM25, build_vocab, evaluate, make_processor,  # noqa: E402
                    ranks_for_model, sparse_query_matrix)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
ARABIC_RE = re.compile(r"[\u0600-\u06ff]")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    field = sys.argv[1] if len(sys.argv) > 1 else "tafsir_tahlili"
    data = json.load(open(OUT / f"results_{field}.json", encoding="utf-8"))
    best = max((r for r in data["results"] if r["method"] == "BM25"),
               key=lambda r: r["ndcg10"])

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
    ranks = ranks_for_model(W, Q, [q["doc_id"] for q in queries])

    has_arabic = np.array([q.get("mode") == "teks_ayat_arab" for q in queries])
    out = {"field": field, "config": {k: best[k] for k in ("preprocess", "k1", "b")},
           "groups": {}}
    for name, mask in [("query_berisi_teks_ayat", has_arabic),
                       ("query_referensi_surah_ayat", ~has_arabic)]:
        if mask.sum() == 0:
            continue
        out["groups"][name] = {"n_queries": int(mask.sum()),
                               **{k: round(v, 4) for k, v in
                                  evaluate(ranks[mask]).items() if k != "ap_per_query"}}
    with open(OUT / f"query_type_{field}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
