# Tabel hasil (translation)

Korpus: 6236 ayat · Query: 13576 · Wilcoxon optimal vs default: p = 5.82e-142

## Tabel grid nDCG@10 (praproses dasar)

| k1 \ b | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| 0.9 | 0.0016 | 0.0011 | 0.0011 | 0.0010 | 0.0010 |
| 1.2 | 0.0016 | 0.0011 | 0.0009 | 0.0010 | 0.0008 |
| 1.5 | 0.0016 | 0.0009 | 0.0009 | 0.0009 | 0.0009 |
| 2 | 0.0014 | 0.0008 | 0.0008 | 0.0009 | 0.0008 |

## Tabel efek praproses (konfigurasi terbaik per praproses)

| Praproses | k1 | b | MAP | nDCG@10 | MRR@10 | Recall@100 |
|---|---|---|---|---|---|---|
| basic | 0.9 | 0 | 0.0041 | 0.0016 | 0.0011 | 0.0333 |
| stopword | 0.9 | 0 | 0.0074 | 0.0016 | 0.0012 | 0.0329 |
| stemming | 0.9 | 0 | 0.0040 | 0.0018 | 0.0011 | 0.0339 |
| stopword+stemming | 0.9 | 0 | 0.0075 | 0.0017 | 0.0012 | 0.0336 |

## Tabel baseline

| Konfigurasi | MAP | nDCG@10 | MRR@10 | Recall@100 |
|---|---|---|---|---|
| BM25 default (1.2, 0.75) | 0.0029 | 0.0008 | 0.0005 | 0.0192 |
| BM25 optimal (0.9, 0, stemming) | 0.0040 | 0.0018 | 0.0011 | 0.0339 |
| TF-IDF cosine | 0.0031 | 0.0009 | 0.0006 | 0.0181 |
