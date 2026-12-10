"""Load and validate configs/baseline.json; compute its hash."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / 'configs' / 'baseline.json'

REQUIRED = {
    'tokenizer': ['min_len', 'max_len', 'stopwords', 'stem'],
    'fields': ['head_chars', 'include_url'],
    'bm25': ['k1', 'b', 'w_body', 'w_head', 'query_tf', 'top_k'],
    'evidence': ['quote_docs', 'quote_chars', 'min_chars', 'max_chars'],
}

def load_config(path=DEFAULT_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    for section, keys in REQUIRED.items():
        if section not in cfg:
            raise ValueError(f'baseline config missing section {section!r}')
        for key in keys:
            if key not in cfg[section]:
                raise ValueError(f'baseline config missing {section}.{key}')
    b, ev = cfg['bm25'], cfg['evidence']
    if not 1 <= b['top_k'] <= 10:
        raise ValueError('bm25.top_k must be in 1..10 (course limit)')
    if b['query_tf'] not in ('binary', 'count'):
        raise ValueError('bm25.query_tf must be binary or count')
    if not (1 <= ev['quote_docs'] <= 5 and 20 <= ev['min_chars'] <= ev['quote_chars'] <= ev['max_chars'] <= 1200):
        raise ValueError('evidence limits violate the course budget')
    return cfg

def config_hash(cfg: dict) -> str:
    """sha256 of the canonical JSON of the method-defining parts (not tuning provenance)."""
    core = {k: cfg[k] for k in sorted(REQUIRED)}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def tokenizer_fields_hash(cfg: dict) -> str:
    """Only what affects the index content: tokenizer + fields."""
    core = {'tokenizer': cfg['tokenizer'], 'fields': cfg['fields']}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
