"""Statistik korpus dan qrels untuk Tabel 1 paper.

Output: output/corpus_stats.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    corpus = load_jsonl(ROOT / "data/processed/corpus.jsonl")
    queries = load_jsonl(ROOT / "data/processed/queries.jsonl")

    def stats(vals):
        a = np.asarray([v for v in vals if v is not None], dtype=float)
        return {"mean": round(float(a.mean()), 1), "median": round(float(np.median(a)), 1),
                "min": int(a.min()), "max": int(a.max())}

    fields = {}
    for key in ("translation", "tafsir_wajiz", "tafsir_tahlili"):
        texts = [d[key] for d in corpus if d[key]]
        fields[key] = {
            "docs_nonempty": len(texts),
            "chars": stats([len(t) for t in texts]),
            "words": stats([len(t.split()) for t in texts]),
        }

    template_counts = Counter(q["template"] for q in queries)
    query_len = stats([len(q["query"].split()) for q in queries])
    target_counts = Counter(q["doc_id"] for q in queries)

    summary = {
        "n_docs": len(corpus),
        "n_surahs": len({d["surah"] for d in corpus}),
        "n_queries": len(queries),
        "n_unique_target_docs": len(target_counts),
        "max_queries_per_target": max(target_counts.values()),
        "query_words": query_len,
        "templates": dict(template_counts.most_common()),
        "fields": fields,
    }
    OUT.mkdir(exist_ok=True)
    with open(OUT / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:2500])


if __name__ == "__main__":
    main()
