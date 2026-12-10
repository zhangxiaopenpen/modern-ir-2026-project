"""Determinism of the pipeline: toy corpus (synthetic) and real corpus (model-free, real data)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from ir2026 import Corpus, CorpusTools, load_policy
from ir_baseline.index import build_index, index_key
from ir_baseline import pipeline
from tests._toy import DEFAULT_CFG, make_corpus
from tests._real import ROOT, needs_corpus, ensure_index

LIMITS = load_policy(ROOT / 'configs' / 'default.json')['limits']

def run_once(corpus_root, qid, text, cfg):
    tools = CorpusTools(Corpus(corpus_root), qid, LIMITS, method_type='retrieval')
    result = pipeline.solve_question({'id': qid, 'question': text}, tools, None, cfg)
    return result, tools.trace

class DeterminismTests(unittest.TestCase):
    def test_toy_pipeline_repeats_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = make_corpus(Path(tmp) / 'corpus')
            cache = Path(tmp) / 'cache'
            build_index(corpus, cache / index_key(corpus, DEFAULT_CFG), DEFAULT_CFG, workers=1)
            os.environ['IR_INDEX_CACHE'] = str(cache)
            try:
                pipeline._INDEX.clear()
                a, ta = run_once(corpus, 'q1', 'brown fox rockets launch', DEFAULT_CFG)
                pipeline._INDEX.clear()
                b, tb = run_once(corpus, 'q1', 'brown fox rockets launch', DEFAULT_CFG)
            finally:
                os.environ.pop('IR_INDEX_CACHE', None)
            self.assertEqual(a, b)
            strip = lambda tr: [{k: v for k, v in e.items() if k != 'elapsed_ms'} for e in tr]
            self.assertEqual(strip(ta), strip(tb))
            self.assertTrue(a['doc_ids'])
            self.assertEqual(len(a['doc_ids']), len(set(a['doc_ids'])))

    @needs_corpus
    def test_real_corpus_repeats_exactly(self):
        ensure_index()
        from ir_baseline.config import load_config
        cfg = load_config()
        questions = [json.loads(l) for l in (ROOT / 'datas' / 'dev.jsonl').read_text(encoding='utf-8').splitlines()][:8]
        for q in questions:
            a, _ = run_once(ROOT / 'corpus', q['id'], q['question'], cfg)
            pipeline._INDEX.clear()
            b, _ = run_once(ROOT / 'corpus', q['id'], q['question'], cfg)
            self.assertEqual(a['doc_ids'], b['doc_ids'])
            self.assertEqual(a['evidence'], b['evidence'])

CROSS_PROCESS_SNIPPET = '''
import sys, random
sys.path.insert(0, '__ROOT__')
from ir_baseline.evidence import best_passage
random.seed(7)
terms = ['w%d' % i for i in range(9)]
weights = {t: random.choice([0.001, 0.37, 1.9, 7.3, 123.456, 1e4]) * random.random() for t in terms}
# every sentence mentions all terms (in different order): all windows tie on the matched set, so only float
# rounding (summation order over a set) can separate them. Verified to give 4 different outputs over 8 hash
# seeds when sum() iterates the raw set, and exactly 1 with sorted().
sents = []
for k in range(40):
    order = terms[:]; random.shuffle(order)
    sents.append(' '.join(order))
text = '. '.join(sents) + '.'
lim = {'quote_chars': 200, 'min_chars': 20, 'max_chars': 1200}
print(best_passage(text, terms, weights, lim, {'min_len': 1, 'max_len': 40, 'stopwords': None, 'stem': False}))
'''

class CrossProcessTests(unittest.TestCase):
    def test_evidence_independent_of_hash_seed(self):
        """Regression: set iteration order (PYTHONHASHSEED) must not change the selected passage."""
        import subprocess, sys
        outs = set()
        for seed in range(8):
            r = subprocess.run([sys.executable, '-c', CROSS_PROCESS_SNIPPET.replace('__ROOT__', str(ROOT))], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONHASHSEED=str(seed)))
            self.assertEqual(r.returncode, 0, r.stderr)
            outs.add(r.stdout.strip())
        self.assertEqual(len(outs), 1, outs)

if __name__ == '__main__':
    unittest.main()
