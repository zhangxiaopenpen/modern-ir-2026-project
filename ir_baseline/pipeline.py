"""Fixed retrieval pipeline: tokenise -> two-field BM25 -> verbatim evidence. No model, no labels, no network."""
from __future__ import annotations
import os
import time
from pathlib import Path

from .bm25 import prepare_query, score_query, top_k
from .config import DEFAULT_PATH, config_hash, load_config
from .evidence import best_passage
from .index import index_key, load_index
from .tokenize import analyze

ROOT = Path(__file__).resolve().parent.parent
_INDEX = {}

def get_index(corpus_root, cfg, cache=None):
    cache = Path(cache or os.environ.get('IR_INDEX_CACHE') or ROOT / 'index_cache')
    path = cache / index_key(corpus_root, cfg)
    if not (path / 'meta.json').exists():
        # Never build inside a query (it would eat the per-question budget): fail loudly instead.
        raise FileNotFoundError(f'Index missing at {path}; run scripts/build_index.py (or bash run.sh) first')
    if path not in _INDEX:
        _INDEX[path] = load_index(path)
    return _INDEX[path]

def _ms(start):
    return (time.monotonic() - start) * 1000.0

def solve_question(question: dict, tools, runner_config: dict | None = None, cfg: dict | None = None) -> dict:
    """Solve one question. ``tools`` is the course CorpusTools in retrieval mode (used for logging + corpus text)."""
    cfg = cfg or load_config(os.environ.get('IR_BASELINE_CONFIG') or DEFAULT_PATH)
    bm, ev, tcfg = cfg['bm25'], cfg['evidence'], cfg['tokenizer']
    index = get_index(tools.corpus.root, cfg)

    t0 = time.monotonic()
    tokens = analyze(question['question'], tcfg)
    pairs, n_unknown = prepare_query(index, tokens, bm)
    tools.record_retrieval(
        stage='tokenize',
        arguments={'question_chars': len(question['question']), 'tokenizer': tcfg},
        output={'n_tokens': len(tokens), 'n_distinct_known_terms': len(pairs), 'n_unknown_terms': n_unknown,
                'terms': [t for t, _, _ in pairs][:200]},
        doc_ids=[], elapsed_ms=_ms(t0))

    t1 = time.monotonic()
    scores, used = score_query(index, tokens, bm)
    hits = top_k(scores, index.doc_ids, bm['top_k'])
    ranked = [d for d, _ in hits]
    tools.record_retrieval(
        stage='bm25_search',
        arguments={'top_k': bm['top_k'], 'k1': bm['k1'], 'b': bm['b'], 'w_body': bm['w_body'], 'w_head': bm['w_head'],
                   'query_tf': bm['query_tf'], 'n_query_terms': len(used)},
        output={'hits': [{'doc_id': d, 'score': round(s, 6)} for d, s in hits], 'n_scored_docs': int((scores > 0).sum())},
        doc_ids=ranked, elapsed_ms=_ms(t1))

    t2 = time.monotonic()
    weights = {t: w for t, w in used}
    quotes, spans = [], []
    for doc_id in ranked[:ev['quote_docs']]:
        text = tools.corpus.text(doc_id)
        span = best_passage(text, [t for t, _ in used], weights, ev, tcfg)
        if span is None:
            continue
        s, e = span
        quote = text[s:e]
        assert quote in text and ev['min_chars'] <= len(quote) <= ev['max_chars']
        quotes.append({'doc_id': doc_id, 'text': quote})
        spans.append({'doc_id': doc_id, 'start': s, 'end': e, 'chars': e - s})
    tools.record_retrieval(
        stage='evidence_select',
        arguments={'quote_docs': ev['quote_docs'], 'quote_chars': ev['quote_chars']},
        output={'spans': spans}, doc_ids=ranked[:ev['quote_docs']], elapsed_ms=_ms(t2))

    if not quotes:  # nothing quotable: report no documents rather than unsupported ones (spec FR-005)
        ranked = []
    return {
        'answer': '',
        'doc_ids': ranked,
        'evidence': quotes,
        'status': 'no_answer',  # FR-009: no reader model, so no fabricated answer
        'usage': {'model_input_tokens': 0, 'model_output_tokens': 0, 'token_notes': 'No model used.',
                  'method_config_sha256': config_hash(cfg)},
    }
