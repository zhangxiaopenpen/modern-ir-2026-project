"""Synthetic toy-corpus tests for index build/load and BM25 scoring."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._toy import DEFAULT_CFG, make_corpus
from ir_baseline.index import build_index, load_index
from ir_baseline.bm25 import score_query, top_k
from ir_baseline.tokenize import analyze

class BM25Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.corpus = make_corpus(Path(cls.tmp.name) / 'corpus')
        cls.out = Path(cls.tmp.name) / 'index'
        build_index(cls.corpus, cls.out, DEFAULT_CFG, workers=1)
        cls.index = load_index(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_doc_order_matches_manifest(self):
        self.assertEqual(list(self.index.doc_ids), ['1', '2', '3', '4'])

    def test_exact_formula_single_field(self):
        p = DEFAULT_CFG['bm25']
        q = analyze('rockets fox', DEFAULT_CFG['tokenizer'])
        scores, used = score_query(self.index, q, p)
        # independent re-computation from raw tokenised docs
        docs = {k: analyze((self.corpus / 'docs' / f'{k}.txt').read_text(encoding='utf-8'), DEFAULT_CFG['tokenizer'])
                for k in ['1', '2', '3', '4']}
        N = 4
        avg = sum(len(v) for v in docs.values()) / N
        expected = {}
        for k, toks in docs.items():
            s = 0.0
            for t in dict.fromkeys(q):
                df = sum(t in set(v) for v in docs.values())
                if not df:
                    continue
                idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                tf = toks.count(t)
                s += idf * tf * (p['k1'] + 1) / (tf + p['k1'] * (1 - p['b'] + p['b'] * len(toks) / avg))
            expected[k] = s
        for i, k in enumerate(self.index.doc_ids):
            self.assertAlmostEqual(float(scores[i]), expected[str(k)], places=5)

    def test_ranking_and_tie_break_by_doc_id(self):
        scores = np.array([1.0, 2.0, 2.0, 0.0])
        ids = np.array(['10', '9', '8', '7'])
        hits = top_k(scores, ids, 10)
        self.assertEqual([h[0] for h in hits], ['8', '9', '10'])  # tie 9/8 -> lexicographic doc_id; zero dropped

    def test_empty_and_unknown_query(self):
        scores, used = score_query(self.index, [], DEFAULT_CFG['bm25'])
        self.assertEqual(float(scores.sum()), 0.0)
        scores, used = score_query(self.index, ['zzzzunknown'], DEFAULT_CFG['bm25'])
        self.assertEqual(float(scores.sum()), 0.0)
        self.assertEqual(top_k(scores, self.index.doc_ids, 10), [])

    def test_head_field_weight_changes_scores(self):
        q = analyze('garden', DEFAULT_CFG['tokenizer'])
        s0, _ = score_query(self.index, q, dict(DEFAULT_CFG['bm25'], w_head=0.0))
        s1, _ = score_query(self.index, q, dict(DEFAULT_CFG['bm25'], w_head=2.0))
        self.assertGreater(float(s1.sum()), float(s0.sum()))  # url token 'garden' lives in head field

    def test_top_k_is_deterministic(self):
        q = analyze('brown fox rocket', DEFAULT_CFG['tokenizer'])
        a = top_k(score_query(self.index, q, DEFAULT_CFG['bm25'])[0], self.index.doc_ids, 10)
        b = top_k(score_query(self.index, q, DEFAULT_CFG['bm25'])[0], self.index.doc_ids, 10)
        self.assertEqual(a, b)

if __name__ == '__main__':
    unittest.main()
