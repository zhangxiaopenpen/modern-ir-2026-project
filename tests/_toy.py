"""Synthetic toy corpus helpers (SYNTHETIC validation only, not model-backed evidence)."""
import json
import hashlib
from pathlib import Path

DOCS = {
    '1': 'Title: Alpha rockets\n\nThe quick brown fox jumps over the lazy dog. Rockets use liquid fuel. Alpha rockets fly high.',
    '2': 'Beta gardens grow tomatoes. Tomatoes need water and sun. The garden is green and quiet today.',
    '3': 'Gamma rockets and rockets and rockets! Rocket science is hard. The brown fox watches the rocket launch.',
    '4': 'x',
}
URLS = {'1': 'https://example.org/alpha', '2': 'https://example.org/garden', '3': 'https://example.org/gamma', '4': ''}

def make_corpus(root):
    root = Path(root)
    (root / 'docs').mkdir(parents=True, exist_ok=True)
    rows = []
    for doc_id, text in DOCS.items():
        (root / 'docs' / f'{doc_id}.txt').write_text(text, encoding='utf-8')
        data = text.encode('utf-8')
        rows.append({'doc_id': doc_id, 'path': f'docs/{doc_id}.txt', 'url': URLS[doc_id], 'bytes': len(data),
                     'chars': len(text), 'sha256': hashlib.sha256(data).hexdigest()})
    with open(root / 'documents.jsonl', 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    return root

DEFAULT_CFG = {
    'method_label': 'toy',
    'tokenizer': {'min_len': 2, 'max_len': 40, 'stopwords': 'builtin-en-v1', 'stem': True},
    'fields': {'head_chars': 60, 'include_url': True},
    'bm25': {'k1': 1.2, 'b': 0.75, 'w_body': 1.0, 'w_head': 0.0, 'query_tf': 'binary', 'top_k': 10,
             'max_query_terms': None},
    'evidence': {'quote_docs': 5, 'quote_chars': 120, 'min_chars': 20, 'max_chars': 1200},
}
