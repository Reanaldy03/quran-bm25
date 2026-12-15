"""Bangun korpus ayat + qrels dari data mentah.

Sumber:
  data/surah.csv              korpus tafsir (6.236 ayat, Kemenag)
  data/quran_id_alpaca.jsonl   pasangan pertanyaan-jawaban (emhaihsan)

Output (di data/processed/):
  corpus.jsonl  {doc_id, surah, ayah, translation, tafsir_wajiz, tafsir_tahlili}
  queries.jsonl {qid, query, doc_id, template}
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "processed"

ARABIC_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\s\u064b-\u065f\u0670]+")


def normalize_arabic(text: str) -> str:
    text = re.sub(r"[\u064b-\u065f\u0670\u06d6-\u06ed]", "", text)  # harakat
    text = text.replace("\u0671", "\u0627")  # alif wasla -> alif
    text = text.replace("\u0622", "\u0627").replace("\u0623", "\u0627").replace("\u0625", "\u0627")
    return re.sub(r"\s+", " ", text).strip()


def load_corpus():
    docs = []
    with open(DATA / "surah.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            docs.append({
                "doc_id": int(row["id"]),
                "surah": int(row["surah_id"]),
                "ayah": int(row["ayah"]),
                "surah_latin": row["surah_latin"].strip(),
                "translation": row["translation"],
                "tafsir_wajiz": row["tafsir_wajiz"],
                "tafsir_tahlili": row["tafsir_tahlili"],
                "arabic": row["arabic"],
            })
    return docs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = load_corpus()

    by_arabic = {}
    for d in docs:
        by_arabic.setdefault(normalize_arabic(d["arabic"]), []).append(d["doc_id"])
    surah_names = {}
    for d in docs:
        surah_names.setdefault(d["surah"], set()).add(d["surah_latin"].lower())

    def resolve(instruction, inp):
        """Return list doc_id kandidat untuk satu baris alpaca."""
        text_in = inp.strip()
        m = re.search(r"\(([^)]+)\)\s*ayat\s*(\d+)", text_in) or re.search(
            r"ayat\s*(\d+)", text_in)
        if m and m.lastindex == 2:
            name, ayah = m.group(1).lower(), int(m.group(2))
            surah = next((s for s, names in surah_names.items()
                          if any(name.split()[0] in n for n in names)), None)
            if surah is None:
                return [], None
            return [d["doc_id"] for d in docs
                    if d["surah"] == surah and d["ayah"] == ayah], "referensi_surah_ayat"
        # input berupa teks Arab polos ("ayat ini <arabic>")
        arabic = ARABIC_RE.search(text_in)
        if arabic:
            key = normalize_arabic(arabic.group(0))
            if len(key) >= 10:
                return by_arabic.get(key, []), "teks_ayat_arab"
        return [], None

    rows, stats = [], Counter()
    with open(DATA / "quran_id_alpaca.jsonl", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            cands, mode = resolve(item["instruction"], item["input"])
            template = item["instruction"].strip()
            if len(cands) != 1:
                stats["unresolved" if not cands else "ambiguous"] += 1
                continue
            stats["resolved"] += 1
            rows.append({
                "query": f'{item["instruction"]} {item["input"]}'.strip(),
                "doc_id": cands[0],
                "template": template, "mode": mode,
            })

    # dedupe (query sama -> satu), jaga qrels deterministik
    seen, queries = set(), []
    for r in rows:
        if r["query"] in seen:
            continue
        seen.add(r["query"])
        queries.append({"qid": f"q{len(queries) + 1}", **r})

    with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(OUT / "queries.jsonl", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print("docs:", len(docs), "queries:", len(queries), dict(stats))
    print("template terbanyak:", Counter(q["template"] for q in queries).most_common(8))


if __name__ == "__main__":
    main()
