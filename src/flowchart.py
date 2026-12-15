"""Generator flowchart alur penelitian, dua versi lebar.

  figures/flow_pipeline_1col.png  alur vertikal detail, lebar ~3.4 in
  figures/flow_pipeline_2col.png  alur horizontal ringkas, lebar ~7.0 in

Label tahap ditulis sebagai baris pertama node pembuka tiap kelompok (tanpa
kotak cluster), sehingga tidak mungkin ada panah yang memotong label.
Alur dimulai "Mulai" (oval) dan diakhiri "Selesai" (oval).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

HIGHLIGHT = 'fillcolor="#bf4520", fontcolor="#ffffff", color="#bf4520", penwidth=1.1'
FOCUS = 'fillcolor="#fdf1ec", color="#bf4520", penwidth=1.1'
END = 'shape=oval, style="filled", fillcolor="#e6e6e6", penwidth=0.8'


def header(rankdir, nodesep, ranksep, fs, pen, margin):
    return (f'digraph Alur {{\n'
            f'  rankdir={rankdir};\n'
            f'  graph [fontname="Helvetica", bgcolor="white", pad="0.08",'
            f' nodesep={nodesep}, ranksep={ranksep}];\n'
            f'  node [fontname="Helvetica", shape=box, style="rounded,filled",'
            f' fillcolor="#ffffff", color="#2d3142", penwidth={pen},'
            f' fontsize={fs}, margin="{margin}"];\n'
            f'  edge [color="#4f5d75", arrowsize=0.5, penwidth={pen}];\n')


def dot_1col():
    return header("TB", 0.16, 0.26, 8, 0.8, "0.10,0.05") + f"""
  mulai [label="Mulai", {END}];

  d1 [label="Tahap 1 · Penyiapan data\\nKorpus: 6.236 ayat, 114 surah\\n(terjemahan, tafsir wajiz, tahlili)", fillcolor="#f5f5f5"];
  d2 [label="Pasangan pertanyaan-jawaban\\n(25.740 baris)"];
  d3 [label="Resolusi ayat target\\n(rujukan surah-ayat / teks Arab)", {HIGHLIGHT}];
  d4 [label="13.576 query + qrels\\n(1 ayat relevan per query)"];

  p1 [label="Tahap 2 · Praproses (4 konfigurasi)\\nCase folding + normalisasi NFKD\\ntokenisasi Latin dan Arab"];
  p2 [label="Stopword removal (opsional)"];
  p3 [label="Stemming Latin saja (opsional)"];

  i1 [label="Tahap 3 · Indeks dan pembobotan\\nBM25: grid 4 x 5, k1 (0,9-2,0) x b (0-1)", {FOCUS}];
  i2 [label="TF-IDF cosine (baseline)"];

  e1 [label="Tahap 4 · Evaluasi dan analisis\\nMAP, nDCG@10, MRR@10, Recall@100"];
  e2 [label="Uji Wilcoxon optimal vs default"];
  e3 [label="Analisis kesalahan\\n(overlap leksikal, tipe query)"];

  selesai [label="Selesai", {END}];

  mulai -> d1;
  d1 -> d3 [style=dashed];
  d2 -> d3 [style=dashed];
  d3 -> d4;
  d4 -> p1;
  p1 -> p2 -> p3;
  p3 -> i1 [color="#bf4520", penwidth=1.1];
  p3 -> i2;
  i1 -> e1 [color="#bf4520", penwidth=1.1];
  i2 -> e1;
  e1 -> e2 -> e3;
  e3 -> selesai;
}}
"""


def dot_2col():
    """Alur horizontal satu baris; teks dipadatkan agar lebar <= 7 in."""
    return header("LR", 0.12, 0.18, 7, 0.8, "0.06,0.035") + f"""
  mulai [label="Mulai", {END}];

  d [label="Tahap 1 · Data\\n6.236 ayat\\n114 surah", fillcolor="#f5f5f5"];
  r [label="Resolusi ayat\\n13.576 query\\n+ qrels", {HIGHLIGHT}];
  p [label="Tahap 2\\nPraproses\\n4 konfigurasi"];
  i [label="Tahap 3 · Indeks\\nBM25 k1 x b\\n+ TF-IDF", {FOCUS}];
  e [label="Tahap 4 · Evaluasi\\nMAP, nDCG@10\\nWilcoxon, error"];

  selesai [label="Selesai", {END}];

  mulai -> d -> r -> p;
  p -> i [color="#bf4520", penwidth=1.1];
  i -> e [color="#bf4520", penwidth=1.1];
  e -> selesai;
}}
"""


VARIANTS = {"1col": dot_1col, "2col": dot_2col}


def render(variant):
    dot = FIG / f"flow_pipeline_{variant}.dot"
    png = FIG / f"flow_pipeline_{variant}.png"
    dot.write_text(VARIANTS[variant](), encoding="utf-8")
    subprocess.run(["dot", "-Tpng", "-Gdpi=300", str(dot), "-o", str(png)], check=True)
    out = subprocess.run(["dot", "-Tsvg", str(dot)], capture_output=True, text=True,
                         check=True).stdout
    head = out.split("<svg", 1)[1].split(">", 1)[0]
    print(f"{png.name}: {png.stat().st_size} bytes | {head.strip()[:120]}")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for var in (sys.argv[1:] or list(VARIANTS)):
        render(var)
