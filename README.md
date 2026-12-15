# Kalibrasi Parameter BM25 untuk Temu Kembali Ayat Al-Qur'an Berdasarkan Tafsir Berbahasa Indonesia

Repositori eksperimen untuk paper dengan judul di atas.

## Struktur

```
data/
  surah.csv                    korpus 6.236 ayat (terjemahan + tafsir wajiz/tahlili)
  quran_id_alpaca.jsonl         25.740 pasangan pertanyaan-jawaban
  processed/
    corpus.jsonl               korpus yang sudah diparse
    queries.jsonl              13.576 query + doc_id ayat target
src/
  build_qrels.py               bangun korpus + qrels dari data mentah
  common.py                    praproses, BM25, TF-IDF cosine, metrik IR
  experiment.py                sweep k1 x b, variasi praproses, baseline
  error_analysis.py            analisis query gagal
  figures.py                   grafik hasil (matplotlib)
  tables.py                    tabel markdown siap tempel
  query_type_analysis.py       performa per tipe query (teks ayat vs rujukan surah)
  corpus_stats.py              statistik korpus untuk Tabel 1
output/                        hasil JSON/CSV/log
figures/                       gambar paper + sumber Graphviz
.pylib/                        dependensi lokal (numpy, scipy, matplotlib, Sastrawi)

## Setup

Tidak perlu venv:

```bash
pip install --target .pylib numpy scipy matplotlib Sastrawi
export PYTHONPATH=$PWD/.pylib
```

## Reproduksi

```bash
PYTHONPATH=$PWD/.pylib python3 src/build_qrels.py
PYTHONPATH=$PWD/.pylib python3 src/corpus_stats.py
PYTHONPATH=$PWD/.pylib python3 src/experiment.py --field tafsir_tahlili
PYTHONPATH=$PWD/.pylib python3 src/error_analysis.py tafsir_tahlili
PYTHONPATH=$PWD/.pylib python3 src/figures.py tafsir_tahlili
PYTHONPATH=$PWD/.pylib python3 src/tables.py tafsir_tahlili
dot -Tpng -Gdpi=200 figures/flow_pipeline.dot -o figures/flow_pipeline.png
```

Field yang bisa dipakai: `tafsir_tahlili`, `tafsir_wajiz`, `translation`, `all`.

## Desain eksperimen

- **Korpus**: 6.236 ayat, satu dokumen per ayat.
- **Query**: 13.576 query dari pasangan pertanyaan-jawaban; ayat target = ayat yang
  dijawab. Satu query punya tepat satu dokumen relevan.
- **Praproses**: 4 konfigurasi (dasar; stopword; stemming; stopword+stemming),
  stemmer/stopword Sastrawi.
- **BM25**: grid k1 ∈ {0.9, 1.2, 1.5, 2.0} × b ∈ {0, 0.25, 0.5, 0.75, 1.0} = 20
  konfigurasi per praproses (84 total termasuk semua praproses).
- **Baseline**: TF-IDF (log tf, smoothed idf) + cosine.
- **Metrik**: MAP, nDCG@10, MRR@10, Recall@100; uji Wilcoxon pada AP per query
  (optimal vs default).
