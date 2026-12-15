# Tabel hasil (tafsir_tahlili)

Korpus: 6236 ayat · Query: 13576 · Wilcoxon optimal vs default: p = 0.842

## Tabel grid nDCG@10 (praproses dasar)

| k1 \ b | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| 0.9 | 0.0076 | 0.0080 | 0.0080 | 0.0081 | 0.0080 |
| 1.2 | 0.0075 | 0.0079 | 0.0077 | 0.0078 | 0.0080 |
| 1.5 | 0.0073 | 0.0078 | 0.0077 | 0.0076 | 0.0078 |
| 2 | 0.0072 | 0.0075 | 0.0075 | 0.0075 | 0.0075 |

## Tabel efek praproses (konfigurasi terbaik per praproses)

| Praproses | k1 | b | MAP | nDCG@10 | MRR@10 | Recall@100 |
|---|---|---|---|---|---|---|
| basic | 0.9 | 0.75 | 0.0077 | 0.0081 | 0.0061 | 0.0476 |
| stopword | 0.9 | 0.75 | 0.0077 | 0.0081 | 0.0061 | 0.0464 |
| stemming | 0.9 | 0.75 | 0.0071 | 0.0074 | 0.0056 | 0.0433 |
| stopword+stemming | 0.9 | 0.75 | 0.0071 | 0.0075 | 0.0056 | 0.0430 |

## Tabel baseline

| Konfigurasi | MAP | nDCG@10 | MRR@10 | Recall@100 |
|---|---|---|---|---|
| BM25 default (1.2, 0.75) | 0.0075 | 0.0079 | 0.0059 | 0.0457 |
| BM25 optimal (0.9, 0.75, stopword) | 0.0077 | 0.0081 | 0.0061 | 0.0464 |
| TF-IDF cosine | 0.0086 | 0.0092 | 0.0070 | 0.0492 |
