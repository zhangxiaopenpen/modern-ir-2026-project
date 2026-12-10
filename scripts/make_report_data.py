#!/usr/bin/env python3
"""Generate every number/case the report needs from result files (+ dev labels, post-hoc only).

Outputs in <run-dir>/report/: metrics.json, per_query.csv, cost.json, failure_taxonomy.json, cases.md.
Labels are read here for POST-HOC ANALYSIS of a finished run; they never feed back into retrieval.
Deterministic: re-running yields identical files except the measured peak-RSS / timing fields of cost.json.
"""
import argparse
import csv
import json
import os
import resource
import statistics
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ir2026 import Corpus, CorpusTools, evaluate, load_policy, load_questions, normalize_answer, read_jsonl  # noqa: E402
from ir_baseline.bm25 import score_query  # noqa: E402
from ir_baseline.config import load_config  # noqa: E402
from ir_baseline.index import index_key, load_index  # noqa: E402
from ir_baseline.pipeline import solve_question  # noqa: E402
from ir_baseline.tokenize import analyze  # noqa: E402

CATEGORIES = ['hit@1', 'hit@2-10', 'gold_ranked_11-100', 'gold_beyond_100', 'runtime_failure']
CATEGORY_MEANING = {
    'hit@1': 'a gold document is ranked first',
    'hit@2-10': 'a gold document is in the top 10 but not first',
    'gold_ranked_11-100': 'gold exists in the ranking at positions 11-100 (ranking weakness: found but ranked too low)',
    'gold_beyond_100': 'gold ranked >100 or has no lexical overlap at all (document not found)',
    'runtime_failure': 'status error / timeout / budget_exceeded (budget or crash)',
}

def squash(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def gold_rank(scores, doc_ids, gold_ids):
    """1-based rank of the best-ranked gold doc under (score desc, doc_id asc); None if unscored."""
    best = None
    for g in gold_ids:
        i = int(np.flatnonzero(doc_ids == g)[0])
        s = scores[i]
        if s <= 0:
            continue
        rank = 1 + int(((scores > s) | ((scores == s) & (doc_ids < g))).sum())
        best = rank if best is None else min(best, rank)
    return best

def title_of(text, url):
    for line in text.splitlines():
        line = line.strip().removeprefix('title:').strip().strip('-').strip()
        if line:
            return line[:90]
    return url

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=['train', 'dev'], default='dev')
    p.add_argument('--run-dir', type=Path, required=True)
    args = p.parse_args()
    run = args.run_dir
    info = json.loads((run / 'run_info.json').read_text(encoding='utf-8'))
    policy = load_policy(ROOT / 'configs/default.json')
    questions = load_questions(ROOT / 'datas' / f'{args.split}.jsonl')
    results = read_jsonl(run / 'results.jsonl')
    labels = read_jsonl(ROOT / 'datas' / f'{args.split}_labels.jsonl')
    lab = {r['id']: r for r in labels}
    res = {r['id']: r for r in results}
    corpus = Corpus(ROOT / 'corpus')
    cfg_path = ROOT / info['method_config'] if info.get('method_config') and not Path(info['method_config']).is_absolute() else Path(info.get('method_config', ROOT / 'configs/baseline.json'))
    cfg = load_config(cfg_path)
    index = load_index(ROOT / 'index_cache' / index_key(ROOT / 'corpus', cfg))
    out = run / 'report'
    out.mkdir(exist_ok=True)

    # --- metrics (same function as evaluate.py) -------------------------------------------------
    metrics, rows = evaluate(questions, results, labels)
    existing = run / 'metrics.json'
    if existing.exists():
        ref = json.loads(existing.read_text(encoding='utf-8'))
        for k in ('gold_hit_at_1', 'gold_hit_at_5', 'gold_hit_at_10', 'evidence_recall_at_10'):
            if ref[k] != metrics[k]:
                raise SystemExit(f'metrics mismatch with evaluate.py output for {k}: {ref[k]} != {metrics[k]}')
    (out / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # --- per-query post-hoc diagnostics -----------------------------------------------------------
    per, taxonomy = [], {c: [] for c in CATEGORIES}
    for q, row in zip(questions, rows):
        qid, r, L = q['id'], res[q['id']], lab[q['id']]
        scores, _ = score_query(index, analyze(q['question'], cfg['tokenizer']), cfg['bm25'])
        rank = gold_rank(scores, index.doc_ids, L['gold_doc_ids'])
        ids = r.get('doc_ids', [])
        ans = squash(L['answer'])
        gold_texts = {g: squash(corpus.text(g)) for g in L['gold_doc_ids']}
        in_gold_doc = any(ans and ans in t for t in gold_texts.values())
        quotes = [x for x in r.get('evidence', []) if x['doc_id'] in L['gold_doc_ids']]
        in_quote = any(ans and ans in squash(x['text']) for x in quotes)
        if r['status'] in ('error', 'timeout', 'budget_exceeded'):
            cat = 'runtime_failure'
        elif row['gold_hit_at_1']:
            cat = 'hit@1'
        elif row['gold_hit_at_10']:
            cat = 'hit@2-10'
        elif rank is not None and rank <= 100:
            cat = 'gold_ranked_11-100'
        else:
            cat = 'gold_beyond_100'
        taxonomy[cat].append(qid)
        per.append({'id': qid, 'status': r['status'], 'category': cat, 'first_gold_rank': rank if rank else '',
                    'gold_hit_at_1': row['gold_hit_at_1'], 'gold_hit_at_5': row['gold_hit_at_5'],
                    'gold_hit_at_10': row['gold_hit_at_10'], 'evidence_recall_at_10': round(row['evidence_recall_at_10'], 4),
                    'answer_in_gold_doc': int(in_gold_doc), 'answer_in_returned_gold_quote': int(in_quote),
                    'n_quotes': len(r.get('evidence', [])), 'elapsed_seconds': r['usage']['elapsed_seconds'],
                    'trace_events': r['usage']['trace_events']})
    with (out / 'per_query.csv').open('w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    n = len(per)
    hit_docs = [x for x in per if x['gold_hit_at_10']]
    tax = {'n_queries': n, 'categories': {c: {'count': len(v), 'share': round(len(v) / n, 4), 'ids': v, 'meaning': CATEGORY_MEANING[c]}
                                          for c, v in taxonomy.items()},
           'evidence_diagnostics': {
               'gold_in_top10': len(hit_docs),
               'gold_in_top10_and_answer_in_gold_doc': sum(x['answer_in_gold_doc'] for x in hit_docs),
               'gold_in_top10_and_answer_in_returned_quote': sum(x['answer_in_returned_gold_quote'] for x in hit_docs),
               'note': 'answer_in_* is a case-insensitive whitespace-normalised substring test of the label answer; '
                       'it is a heuristic (answers can be paraphrased), used only to separate "document found but evidence missed".'},
           'answer_generation': 'No reader model: every question has status no_answer and an empty answer (see spec Clarifications); '
                                'misunderstanding errors are therefore not applicable to this baseline.'}
    (out / 'failure_taxonomy.json').write_text(json.dumps(tax, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # --- cost -------------------------------------------------------------------------------------
    secs = [r['usage']['elapsed_seconds'] for r in results]
    tools_probe = []
    started = time.monotonic()
    for q in questions[:5]:  # in-process re-run of the same pipeline to measure peak memory
        tools = CorpusTools(corpus, q['id'], policy['limits'], method_type='retrieval')
        solve_question(q, tools, None, cfg)
    probe_seconds = (time.monotonic() - started) / 5
    cost = {'queries': n, 'per_query_seconds': {'mean': round(statistics.mean(secs), 4), 'median': round(statistics.median(secs), 4),
                                               'max': max(secs), 'total': round(sum(secs), 3)},
            'note_per_query': 'elapsed_seconds recorded by run.py inside the worker, includes imports and index load',
            'index': {'build_seconds': info.get('index_build_seconds'), 'bytes': info.get('index_bytes'),
                      'n_terms': info.get('index_n_terms'), 'key': info.get('index_key')},
            'peak_rss_mb_inprocess_probe': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            'probe_mean_seconds_warm': round(probe_seconds, 4),
            'model_calls': 0, 'model_input_tokens': 0, 'model_output_tokens': 0, 'tool_calls': 0,
            'hardware': info.get('hardware'), 'library_versions': info.get('library_versions'),
            'gpu_used': False, 'network_used': False}
    (out / 'cost.json').write_text(json.dumps(cost, indent=2) + '\n', encoding='utf-8')

    # --- cases ------------------------------------------------------------------------------------
    def pick(cat, k):
        return sorted(taxonomy[cat], key=lambda x: int(x))[:k]
    succ = pick('hit@1', 2)
    if len(succ) < 2:
        succ += [i for i in pick('hit@2-10', 2 - len(succ))]
    fails = pick('gold_beyond_100', 2) + pick('gold_ranked_11-100', 1)
    miss = [x['id'] for x in per if x['gold_hit_at_10'] and not x['answer_in_returned_gold_quote'] and x['answer_in_gold_doc']]
    fails += sorted(miss, key=int)[:1]
    md = [f'# Case studies ({args.split}, method `{info["method"]}`) — generated by scripts/make_report_data.py\n']
    for kind, qids in (('Success', succ), ('Failure', fails)):
        for qid in qids:
            q = next(x for x in questions if x['id'] == qid); r, L, p_ = res[qid], lab[qid], next(x for x in per if x['id'] == qid)
            md.append(f'## {kind}: query {qid} — category `{p_["category"]}`\n')
            md.append(f'**Question**: {q["question"][:700]}{"…" if len(q["question"]) > 700 else ""}\n')
            md.append(f'**Gold doc(s)** (post-hoc): {", ".join(L["gold_doc_ids"])} · **gold answer**: {L["answer"]} · '
                      f'**first gold rank**: {p_["first_gold_rank"] or "unscored"} · '
                      f'answer in gold doc: {bool(p_["answer_in_gold_doc"])} · answer in returned quote: {bool(p_["answer_in_returned_gold_quote"])}\n')
            md.append('| rank | doc_id | score | GOLD | title / URL |\n|---:|---|---:|:---:|---|')
            tr = read_jsonl(run / 'traces' / f'{qid}.jsonl')
            hits = next(e for e in tr if e['tool'] == 'bm25_search')['output']['hits']
            for i, h in enumerate(hits, 1):
                meta = corpus.docs[h['doc_id']]
                md.append(f'| {i} | {h["doc_id"]} | {h["score"]:.2f} | {"GOLD" if h["doc_id"] in L["gold_doc_ids"] else ""} | '
                          f'{title_of(corpus.text(h["doc_id"])[:400], meta.get("url", "")).replace("|", "/")} |')
            md.append('')
            for x in r['evidence'][:2]:
                md.append(f'> **Quote ({x["doc_id"]})**: {x["text"][:320].replace(chr(10), " ")}{"…" if len(x["text"]) > 320 else ""}\n')
            md.append('**Trace**: ' + '; '.join(f'{e["tool"]} ({e["elapsed_ms"]:.0f} ms, {len(e["doc_ids"])} docs)' for e in tr) + '\n')
    (out / 'cases.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'report_dir': str(out), 'hit@10': metrics['gold_hit_at_10'],
                      'taxonomy': {c: len(v) for c, v in taxonomy.items()}}, indent=2))

if __name__ == '__main__':
    main()
