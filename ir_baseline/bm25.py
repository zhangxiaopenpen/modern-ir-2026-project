"""Two-field BM25 scoring and deterministic top-k.

score(d) = w_body * BM25_body(q, d) + w_head * BM25_head(q, d),
BM25_f = sum_t idf_f(t) * tf * (k1+1) / (tf + k1 * (1 - b + b * len_f(d) / avglen_f)),
idf_f(t) = ln(1 + (N_f - df_f + 0.5) / (df_f + 0.5)), df_f = number of docs with t in field f (N = all docs).
"""
from __future__ import annotations
import math

import numpy as np

def prepare_query(index, tokens: list[str], params: dict):
    """Map tokens to (term_id, query_weight), dropping unknown terms. Returns (list, n_unknown)."""
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    pairs, unknown = [], 0
    for t, c in counts.items():  # insertion order = first occurrence, deterministic
        tid = index.term_id(t)
        if tid is None:
            unknown += 1
            continue
        pairs.append((t, tid, 1.0 if params.get('query_tf', 'binary') == 'binary' else float(c)))
    cap = params.get('max_query_terms')
    if cap:
        pairs.sort(key=lambda p: (-idf(index, 'body', p[1]), p[0]))
        pairs = pairs[:cap]
    return pairs, unknown

def idf(index, name: str, tid: int) -> float:
    f = index.field[name]
    df = int(f['indptr'][tid + 1]) - int(f['indptr'][tid])
    return math.log(1.0 + (index.n_docs - df + 0.5) / (df + 0.5)) if df else 0.0

def score_query(index, tokens: list[str], params: dict):
    """Return (scores[n_docs] float64, used_terms list[(term, idf_body)])."""
    scores = np.zeros(index.n_docs, dtype=np.float64)
    pairs, _ = prepare_query(index, tokens, params)
    k1, b = params['k1'], params['b']
    weights = {'body': params['w_body'], 'head': params['w_head']}
    for term, tid, qw in pairs:
        for name, w in weights.items():
            if w == 0:
                continue
            docs, tf = index.postings(name, tid)
            if len(docs) == 0:
                continue
            f = index.field[name]
            df = len(docs)
            term_idf = math.log(1.0 + (index.n_docs - df + 0.5) / (df + 0.5))
            tf = tf.astype(np.float64)
            norm = k1 * (1.0 - b + b * f['len'][docs] / max(f['avg_len'], 1e-9))
            scores[docs] += w * qw * term_idf * tf * (k1 + 1.0) / (tf + norm)
    used = [(t, idf(index, 'body', tid)) for t, tid, _ in pairs]
    return scores, used

def top_k(scores: np.ndarray, doc_ids: np.ndarray, k: int):
    """Descending score, ties by ascending doc_id string; zero-score docs are not returned."""
    cand = np.flatnonzero(scores > 0)
    if len(cand) == 0:
        return []
    order = np.lexsort((doc_ids[cand], -scores[cand]))[:k]
    return [(str(doc_ids[cand[i]]), float(scores[cand[i]])) for i in order]
