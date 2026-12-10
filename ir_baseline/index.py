"""Build and load the on-disk two-field inverted index.

Layout (see specs/001-baseline-retrieval/data-model.md; plain .npy so that arrays can be memory-mapped,
which keeps the per-question load cost small because the course runner spawns a fresh process per question):

    meta.json, doc_ids.npy, vocab.npy (sorted 'S' bytes), {body,head}_{indptr,indices,tf}.npy, {body,head}_len.npy

Each field is a CSR matrix with one row per term and one column per document (in documents.jsonl order).
"""
from __future__ import annotations
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .config import tokenizer_fields_hash
from .tokenize import analyze

FIELDS = ('body', 'head')

def index_key(corpus_root, cfg: dict) -> str:
    manifest = hashlib.sha256((Path(corpus_root) / 'documents.jsonl').read_bytes()).hexdigest()
    return f'{manifest[:8]}-{tokenizer_fields_hash(cfg)[:8]}'

def _read_manifest(corpus_root):
    rows = []
    with open(Path(corpus_root) / 'documents.jsonl', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def _url_text(url: str) -> str:
    return url or ''

def _doc_job(args):
    path, url, cfg = args
    text = Path(path).read_text(encoding='utf-8')
    tcfg, fcfg = cfg['tokenizer'], cfg['fields']
    body = analyze(text, tcfg)
    head_src = text[:fcfg['head_chars']]
    if fcfg.get('include_url'):
        head_src = _url_text(url) + '\n' + head_src
    head = analyze(head_src, tcfg)
    return Counter(body), len(body), Counter(head), len(head)

def build_index(corpus_root, out_dir, cfg: dict, workers: int | None = None) -> dict:
    """Build the index into ``out_dir`` (created). Returns the meta dict. Query-independent only."""
    started = time.monotonic()
    corpus_root, out_dir = Path(corpus_root), Path(out_dir)
    rows = _read_manifest(corpus_root)
    jobs = [(str(corpus_root / r['path']), r.get('url') or '', cfg) for r in rows]
    workers = workers if workers is not None else min(32, os.cpu_count() or 1)
    if workers > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            results = pool.map(_doc_job, jobs, chunksize=16)
    else:
        results = [_doc_job(j) for j in jobs]
    vocab_set = set()
    for body_c, _, head_c, _ in results:
        vocab_set.update(body_c)
        vocab_set.update(head_c)
    vocab = sorted(vocab_set, key=lambda t: t.encode('utf-8'))
    term_id = {t: i for i, t in enumerate(vocab)}
    n_terms, n_docs = len(vocab), len(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {'n_docs': n_docs, 'n_terms': n_terms}
    for fi, name in enumerate(FIELDS):
        r_idx, c_idx, vals, lens = [], [], [], np.zeros(n_docs, dtype=np.int32)
        for d, res in enumerate(results):
            counter, length = res[2 * fi], res[2 * fi + 1]
            lens[d] = length
            for t, tf in counter.items():
                r_idx.append(term_id[t]); c_idx.append(d); vals.append(tf)
        r_idx = np.asarray(r_idx, dtype=np.int64); c_idx = np.asarray(c_idx, dtype=np.int32)
        vals = np.asarray(vals, dtype=np.int32)
        order = np.lexsort((c_idx, r_idx))  # by term, then doc index
        r_idx, c_idx, vals = r_idx[order], c_idx[order], vals[order]
        indptr = np.zeros(n_terms + 1, dtype=np.int64)
        indptr[1:] = np.cumsum(np.bincount(r_idx, minlength=n_terms))
        np.save(out_dir / f'{name}_indptr.npy', indptr)
        np.save(out_dir / f'{name}_indices.npy', c_idx)
        np.save(out_dir / f'{name}_tf.npy', vals)
        np.save(out_dir / f'{name}_len.npy', lens)
        meta[f'{name}_avg_len'] = float(lens.mean()) if n_docs else 0.0
        meta[f'{name}_nnz'] = int(len(vals))
    np.save(out_dir / 'vocab.npy', np.array([t.encode('utf-8') for t in vocab], dtype='S') if vocab else np.array([], dtype='S1'))
    np.save(out_dir / 'doc_ids.npy', np.array([r['doc_id'] for r in rows], dtype=str))
    import numpy, scipy  # noqa: F401  (versions recorded for reproducibility)
    meta.update({'build_seconds': round(time.monotonic() - started, 3), 'workers': workers,
                 'tokenizer': cfg['tokenizer'], 'fields': cfg['fields'],
                 'python': platform.python_version(), 'numpy': numpy.__version__})
    from importlib.metadata import PackageNotFoundError, version
    try:
        meta['pystemmer'] = version('PyStemmer')
    except PackageNotFoundError:
        pass
    meta['bytes'] = sum(p.stat().st_size for p in out_dir.glob('*.npy'))
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return meta

class Index:
    """Read-only, memory-mapped index."""
    def __init__(self, path):
        path = Path(path)
        self.path = path
        self.meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
        self.doc_ids = np.load(path / 'doc_ids.npy')
        self.vocab = np.load(path / 'vocab.npy', mmap_mode='r')
        self.n_docs = self.meta['n_docs']
        self.field = {}
        for name in FIELDS:
            self.field[name] = {
                'indptr': np.load(path / f'{name}_indptr.npy', mmap_mode='r'),
                'indices': np.load(path / f'{name}_indices.npy', mmap_mode='r'),
                'tf': np.load(path / f'{name}_tf.npy', mmap_mode='r'),
                'len': np.load(path / f'{name}_len.npy'),
                'avg_len': self.meta[f'{name}_avg_len'],
            }

    def term_id(self, term: str):
        key = term.encode('utf-8')
        pos = int(np.searchsorted(self.vocab, key))
        if pos < len(self.vocab) and bytes(self.vocab[pos]) == key:
            return pos
        return None

    def postings(self, name: str, tid: int):
        f = self.field[name]
        s, e = int(f['indptr'][tid]), int(f['indptr'][tid + 1])
        return np.asarray(f['indices'][s:e]), np.asarray(f['tf'][s:e])

def load_index(path) -> Index:
    return Index(path)
