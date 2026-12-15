"""Preprocessing, BM25, TF-IDF cosine, metrik IR, dan helper batch.

Skor query dihitung sebagai perkalian matriks sparse: Q (tf query) @ W (bobot
dokumen per term), lalu peringkat gold doc diekstrak per query.
"""
import math
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

# ---------------------------------------------------------------- preprocessing

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0600-\u06ff]+")


@lru_cache(maxsize=None)
def _norm_char(ch: str) -> str:
    """Buang diakritik latin, sisakan huruf Arab apa adanya."""
    if "\u0600" <= ch <= "\u06ff":
        return ch
    decomposed = unicodedata.normalize("NFKD", ch)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    text = text.lower()
    return "".join(_norm_char(c) for c in text)

@lru_cache(maxsize=None)
def tokenize(text: str) -> tuple[str, ...]:
    """Tokenisasi dengan cache: tiap teks hanya diproses sekali per proses."""
    return tuple(TOKEN_RE.findall(normalize_text(text)))


def make_processor(stemmer=None, stopwords=None,
                   use_stopword=False, use_stemming=False):
    """Return fungsi tokenize dengan konfigurasi preprocessing tertentu.

    stopwords: set kata yang dibuang (dari Sastrawi) atau None.
    """
    memo: dict = globals().setdefault("_STEM_MEMO", {})

    def stem_cached(t: str) -> str:
        # stemming Sastrawi mahal; memoize per token unik (cache lintas konfigurasi)
        s = memo.get(t)
        if s is None:
            s = memo[t] = stemmer.stem(t)
        return s

    def process(text: str) -> list[str]:
        toks = tokenize(text)
        if use_stopword and stopwords is not None:
            toks = [t for t in toks if t not in stopwords]
        if use_stemming and stemmer is not None:
            # Sastrawi mengembalikan string kosong untuk token Arab: hanya
            # stem token Latin, token Arab dibiarkan apa adanya.
            toks = [stem_cached(t) if t.isascii() else t for t in toks]
            toks = [t for t in toks if t]
        return toks
    return process


def build_vocab(tokenized_queries):
    vocab = {}
    for toks in tokenized_queries:
        for t in toks:
            vocab.setdefault(t, len(vocab))
    return vocab


def sparse_query_matrix(tokenized_queries, vocab):
    rows, cols, vals = [], [], []
    for i, toks in enumerate(tokenized_queries):
        tf = defaultdict(int)
        for t in toks:
            tf[vocab[t]] += 1
        for j, c in tf.items():
            rows.append(i)
            cols.append(j)
            vals.append(float(c))
    return csr_matrix((vals, (rows, cols)), shape=(len(tokenized_queries), len(vocab)))


# ---------------------------------------------------------------- model

def build_postings(tokenized_docs, vocab):
    """Array postings ternormalisasi untuk term yang muncul di vocab.

    Return (term_j, doc_i, tf, dl, avgdl, N, n_doc_with_term).
    """
    postings = defaultdict(lambda: ([], []))
    doc_len = np.zeros(len(tokenized_docs), dtype=np.float64)
    for i, toks in enumerate(tokenized_docs):
        doc_len[i] = len(toks)
        tf = defaultdict(int)
        for t in toks:
            tf[t] += 1
        for t, c in tf.items():
            if t in vocab:
                postings[t][0].append(i)
                postings[t][1].append(c)

    term_j, doc_i, tf, dl = [], [], [], []
    for t, (ids, cs) in postings.items():
        j = vocab[t]
        term_j.extend([j] * len(ids))
        doc_i.extend(ids)
        tf.extend(cs)
        dl.extend(doc_len[ids])

    term_j = np.asarray(term_j, dtype=np.int64)
    doc_i = np.asarray(doc_i, dtype=np.int64)
    tf = np.asarray(tf, dtype=np.float64)
    dl = np.asarray(dl, dtype=np.float64)

    df = np.bincount(term_j, minlength=len(vocab))
    N = len(tokenized_docs)
    idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5))
    avgdl = float(doc_len.mean()) if N else 0.0
    return term_j, doc_i, tf, dl, idf, avgdl, N, doc_len


class BM25:
    """Okapi BM25 klasik: idf = ln(1 + (N - df + .5)/(df + .5))."""

    def __init__(self, tokenized_docs, vocab, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        (self.term_j, self.doc_i, self.tf, self.dl,
         self.idf, self.avgdl, self.N, self.doc_len) = build_postings(tokenized_docs, vocab)
        self.shape = (len(vocab), self.N)

    def weight_matrix(self):
        k1, b = self.k1, self.b
        idf = self.idf[self.term_j]
        w = idf * self.tf * (k1 + 1.0) / (
            self.tf + k1 * (1.0 - b + b * self.dl / self.avgdl))
        return csr_matrix((w, (self.term_j, self.doc_i)), shape=self.shape)


class TfidfCosine:
    """Baseline TF-IDF (log tf, smoothed idf) + cosine.

    Dokumen dinormalisasi L2 dengan seluruh term dokumen; query dibobot
    (1 + log tf) * idf lalu dinormalisasi.
    """

    def __init__(self, tokenized_docs, vocab):
        (self.term_j, self.doc_i, self.tf, _dl,
         self.idf, _avgdl, self.N, _doc_len) = build_postings(tokenized_docs, vocab)
        self.shape = (len(vocab), self.N)
        self.n_vocab = len(vocab)
        # norm penuh per dokumen: semua term, bukan hanya yang muncul di query
        df_all = defaultdict(int)
        for toks in tokenized_docs:
            for t in set(toks):
                df_all[t] += 1
        norms = np.zeros(self.N)
        for i, toks in enumerate(tokenized_docs):
            tf = defaultdict(int)
            for t in toks:
                tf[t] += 1
            norms[i] = math.sqrt(sum(((1 + math.log(c))
                                      * (math.log((1 + self.N) / (1 + df_all[t])) + 1.0)) ** 2
                                     for t, c in tf.items())) or 1.0
        self.doc_norms = norms

    def weight_matrix(self):
        w = (1.0 + np.log(self.tf)) * self.idf[self.term_j]
        W = csr_matrix((w, (self.term_j, self.doc_i)), shape=self.shape)
        return W.multiply(csr_matrix(1.0 / self.doc_norms))

    def query_matrix(self, Q):
        """Bobot query (1 + log tf) * idf, lalu L2-normalized."""
        df = np.bincount(self.term_j, minlength=self.n_vocab)
        idf = np.log((1 + self.N) / (1 + df)) + 1.0
        Qw = Q.copy().astype(np.float64)
        Qw.data = 1.0 + np.log(Qw.data)
        Qw = Qw @ csr_matrix(np.diag(idf))
        norms = np.sqrt(np.asarray(Qw.multiply(Qw).sum(axis=1)).ravel())
        return Qw.multiply(csr_matrix(1.0 / np.where(norms == 0, 1.0, norms)[:, None]))


# ---------------------------------------------------------------- metrik

def ranks_for_model(W, Q, gold_ids, chunk=512):
    """Peringkat 1-based gold doc per query (skor lebih besar = rank lebih awal)."""
    gold = np.asarray(gold_ids, dtype=np.int64)
    out = np.empty(Q.shape[0], dtype=np.int64)
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ W).toarray()
        g = gold[s:s + chunk]
        gs = S[np.arange(len(S)), g][:, None]
        out[s:s + chunk] = 1 + (S > gs).sum(axis=1)
    return out


def evaluate(ranks, k10=10, k100=100):
    """Metrik IR dengan satu dokumen relevan per query (binary relevance).

    MAP = mean(1/rank); nDCG@10 = mean(1/log2(rank+1)) untuk rank<=10;
    MRR@10 = mean(1/rank) untuk rank<=10; Recall@100 = fraksi rank<=100.
    """
    ranks = np.asarray(ranks, dtype=np.float64)
    inv = 1.0 / ranks
    return {
        "map": float(inv.mean()),
        "ndcg10": float(np.where(ranks <= k10, 1.0 / np.log2(ranks + 1), 0.0).mean()),
        "mrr10": float(np.where(ranks <= k10, inv, 0.0).mean()),
        "recall100": float((ranks <= k100).mean()),
        "n_queries": int(len(ranks)),
        "ap_per_query": inv.tolist(),
    }
