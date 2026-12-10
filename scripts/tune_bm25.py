#!/usr/bin/env python3
"""Grid-search BM25 parameters on the TRAIN split only, then freeze the winner into configs/baseline.json.

This is the only retrieval-side script that reads labels, and it reads `datas/train_labels.jsonl` only
(Constitution I). It refuses dev/test. Dev is used afterwards, once, to report the frozen configuration.
Selection key: Hit@10, then Hit@5, then Hit@1, then EvidenceRecall@10, then grid order (earlier = simpler).
"""
import argparse
import copy
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ir_baseline.bm25 import score_query, top_k  # noqa: E402
from ir_baseline.config import DEFAULT_PATH, config_hash, load_config  # noqa: E402
from ir_baseline.index import build_index, index_key, load_index  # noqa: E402
from ir_baseline.tokenize import analyze  # noqa: E402

GRID = {
    'stem': [True, False],
    'head_chars': [500, 1000, 2000, 4000],
    'k1': [0.6, 0.9, 1.2, 1.5, 2.0],
    'b': [0.4, 0.6, 0.75, 0.9],
    'w_head': [0.0, 0.5, 1.0, 2.0, 4.0],
    'query_tf': ['binary', 'count'],
    'max_query_terms': [None, 24, 48],
}
_G = {}

def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]

def evaluate_config(job):
    order, (stem, head_chars, k1, b, w_head, qtf, mqt) = job
    index = _G['indexes'][(stem, head_chars)]
    tcfg = _G['cfgs'][(stem, head_chars)]['tokenizer']
    params = {'k1': k1, 'b': b, 'w_body': 1.0, 'w_head': w_head, 'query_tf': qtf, 'max_query_terms': mqt}
    h1 = h5 = h10 = rec = 0.0
    for q in _G['questions']:
        lab = _G['labels'][q['id']]
        scores, _ = score_query(index, analyze(q['question'], tcfg), params)
        ids = [d for d, _ in top_k(scores, index.doc_ids, 10)]
        gold, evid = set(lab['gold_doc_ids']), set(lab['evidence_doc_ids'])
        h1 += bool(gold & set(ids[:1])); h5 += bool(gold & set(ids[:5])); h10 += bool(gold & set(ids[:10]))
        rec += len(evid & set(ids)) / len(evid) if evid else 0.0
    n = len(_G['questions'])
    return {'order': order, 'stem': stem, 'head_chars': head_chars, 'k1': k1, 'b': b, 'w_head': w_head,
            'query_tf': qtf, 'max_query_terms': mqt,
            'hit@1': h1 / n, 'hit@5': h5 / n, 'hit@10': h10 / n, 'evidence_recall@10': rec / n}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', default='train')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--no-write', action='store_true', help='report only; do not modify configs/baseline.json')
    args = p.parse_args()
    if args.split != 'train':
        p.error('Tuning may only use the train split (dev is for confirmation, test is forbidden)')
    base = load_config()
    questions = read_jsonl(ROOT / 'datas' / 'train.jsonl')
    labels = {r['id']: r for r in read_jsonl(ROOT / 'datas' / 'train_labels.jsonl')}
    assert set(labels) == {q['id'] for q in questions} and len(questions) == 100
    indexes, cfgs, builds = {}, {}, {}
    for stem, hc in itertools.product(GRID['stem'], GRID['head_chars']):
        c = copy.deepcopy(base)
        c['tokenizer']['stem'] = stem
        c['fields']['head_chars'] = hc
        path = ROOT / 'index_cache' / index_key(ROOT / 'corpus', c)
        if not (path / 'meta.json').exists():
            tmp = path.with_name(path.name + '.tmp')
            build_index(ROOT / 'corpus', tmp, c, workers=args.workers)
            tmp.rename(path)
        indexes[(stem, hc)] = load_index(path); cfgs[(stem, hc)] = c
        builds[f'stem={stem},head_chars={hc}'] = indexes[(stem, hc)].meta['build_seconds']
    _G.update(indexes=indexes, cfgs=cfgs, questions=questions, labels=labels)
    jobs = list(enumerate(itertools.product(GRID['stem'], GRID['head_chars'], GRID['k1'], GRID['b'],
                                            GRID['w_head'], GRID['query_tf'], GRID['max_query_terms'])))
    started = time.monotonic()
    with mp.get_context('fork').Pool(args.workers) as pool:
        results = pool.map(evaluate_config, jobs, chunksize=4)
    elapsed = time.monotonic() - started
    results.sort(key=lambda r: (-r['hit@10'], -r['hit@5'], -r['hit@1'], -r['evidence_recall@10'], r['order']))
    best = results[0]
    report = {'split': 'train', 'n_questions': len(questions), 'n_configs': len(results), 'grid': GRID,
              'selection_key': 'hit@10, hit@5, hit@1, evidence_recall@10, grid order',
              'tuning_seconds': round(elapsed, 1), 'best': best, 'top20': results[:20],
              'default_config_result': next(r for r in results if (r['stem'], r['head_chars'], r['k1'], r['b'], r['w_head'], r['query_tf'], r['max_query_terms']) == (True, 1000, 1.2, 0.75, 1.0, 'binary', None)),
              'worst': results[-1], 'all': results}
    (ROOT / 'docs').mkdir(exist_ok=True)
    (ROOT / 'docs' / 'tuning_train.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('n_configs', 'tuning_seconds', 'best', 'default_config_result')}, indent=1))
    if args.no_write:
        return
    new = copy.deepcopy(base)
    new['tokenizer']['stem'] = best['stem']; new['fields']['head_chars'] = best['head_chars']
    new['bm25'].update({k: best[k] for k in ('k1', 'b', 'w_head', 'query_tf', 'max_query_terms')})
    new['tuned_on'] = 'train'; new['tuning_report'] = 'docs/tuning_train.json'
    (ROOT / 'configs' / 'baseline.json').write_text(json.dumps(new, indent=2) + '\n', encoding='utf-8')
    print('Frozen config sha256:', config_hash(new))

if __name__ == '__main__':
    main()
