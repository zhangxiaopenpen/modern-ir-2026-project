"""Failures, timeouts and empty results are kept in results/traces/denominators (Constitution III).

Uses the real course runner (run.py) with stub agent modules; needs the corpus and dev labels.
"""
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from ir2026 import evaluate, load_policy, load_questions, read_jsonl
from tests._real import ROOT, needs_corpus

sys.path.insert(0, str(ROOT))
import run as course_run  # noqa: E402

STUBS = {
    'stub_crash': 'def solve(q, tools, config):\n    raise RuntimeError("boom")\n',
    'stub_slow': 'import time\ndef solve(q, tools, config):\n    time.sleep(60)\n',
    'stub_empty': ('def solve(q, tools, config):\n    return {"answer": "", "doc_ids": [], "evidence": [], "status": "no_answer"}\n'),
}

@needs_corpus
class FailurePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.mods = Path(cls.tmp.name) / 'mods'
        cls.mods.mkdir()
        for name, src in STUBS.items():
            (cls.mods / f'{name}.py').write_text(src)
        sys.path.insert(0, str(cls.mods))

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(cls.mods))
        cls.tmp.cleanup()

    def run_stub(self, module, max_seconds=600):
        out = Path(self.tmp.name) / f'out_{module}'
        real_policy = course_run.load_policy
        def short(path):
            cfg = real_policy(path)
            cfg['limits'] = dict(cfg['limits'], max_seconds=max_seconds)
            return cfg
        argv = ['run.py', '--split', 'dev', '--limit', '1', '--agent', module, '--method-label', 'stub-test', '--output', str(out)]
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(course_run, 'load_policy', short):
            course_run.main()
        results = read_jsonl(out / 'results.jsonl')
        return out, results

    def assert_kept(self, out, results, status):
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['status'], status)
        qid = results[0]['id']
        self.assertTrue((out / 'traces' / f'{qid}.jsonl').exists(), 'trace file must exist even on failure')
        questions = [q for q in load_questions(ROOT / 'datas' / 'dev.jsonl') if q['id'] == qid]
        labels = read_jsonl(ROOT / 'datas' / 'dev_labels.jsonl')
        metrics, _ = evaluate(questions, results, labels)
        self.assertEqual(metrics['queries'], 1)       # failed query stays in the denominator
        self.assertEqual(metrics['gold_hit_at_10'], 0)

    def test_crash_becomes_error_record(self):
        out, res = self.run_stub('stub_crash')
        self.assert_kept(out, res, 'error')
        self.assertIn('boom', res[0].get('error', ''))

    def test_timeout_becomes_timeout_record(self):
        out, res = self.run_stub('stub_slow', max_seconds=2)
        self.assert_kept(out, res, 'timeout')
        self.assertIs(res[0]['usage']['tool_calls_complete'], False)

    def test_empty_result_is_kept(self):
        out, res = self.run_stub('stub_empty')
        self.assert_kept(out, res, 'no_answer')

class ConfigUnchangedTests(unittest.TestCase):
    def test_course_limits_not_relaxed(self):
        cfg = json.loads((ROOT / 'configs' / 'default.json').read_text())
        self.assertEqual(cfg['limits'], {'max_tool_calls': 32, 'max_tool_output_chars': 12000, 'max_seconds': 600,
                                         'max_doc_ids': 10, 'max_evidence_quotes': 5, 'min_quote_chars': 20,
                                         'max_quote_chars': 1200})
        self.assertEqual((cfg['release'], cfg['protocol_version']), ('IR2026-BCP-200-v1', 'ir2026.retrieval.v2'))

    def test_baseline_config_within_budget(self):
        from ir_baseline.config import load_config
        cfg = load_config()  # raises if top_k > 10 or evidence limits exceed the course budget
        self.assertLessEqual(cfg['bm25']['top_k'], 10)

if __name__ == '__main__':
    unittest.main()
