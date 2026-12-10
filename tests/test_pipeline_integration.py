"""Integration: toy corpus through validate_results (synthetic) and real runner + run.sh (real data)."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from ir2026 import Corpus, CorpusTools, load_policy, read_jsonl, validate_results
from ir_baseline import pipeline
from ir_baseline.index import build_index, index_key
from tests._toy import DEFAULT_CFG, make_corpus
from tests._real import ROOT, needs_corpus, ensure_index

LIMITS = load_policy(ROOT / 'configs' / 'default.json')['limits']

class ToyIntegration(unittest.TestCase):
    def test_result_passes_course_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus_root = make_corpus(Path(tmp) / 'corpus')
            cache = Path(tmp) / 'cache'
            build_index(corpus_root, cache / index_key(corpus_root, DEFAULT_CFG), DEFAULT_CFG, workers=1)
            os.environ['IR_INDEX_CACHE'] = str(cache)
            try:
                pipeline._INDEX.clear()
                corpus = Corpus(corpus_root)
                questions = [{'id': 'q1', 'question': 'Which rockets use liquid fuel?'},
                             {'id': 'q2', 'question': 'the of and'}]   # stop-word-only query
                traces, results = Path(tmp) / 'traces', []
                traces.mkdir()
                for q in questions:
                    started = time.monotonic()
                    tools = CorpusTools(corpus, q['id'], LIMITS, trace_path=traces / f'{q["id"]}.jsonl', method_type='retrieval')
                    r = pipeline.solve_question(q, tools, None, DEFAULT_CFG)
                    r['id'] = q['id']
                    r['usage'].update({'tool_calls': 0, 'trace_events': len(tools.trace),
                                       'elapsed_seconds': round(time.monotonic() - started, 4), 'tool_calls_complete': True})
                    results.append(r)
                errors = validate_results(questions, results, corpus, LIMITS, traces, method_type='retrieval')
            finally:
                os.environ.pop('IR_INDEX_CACHE', None)
            self.assertEqual(errors, [])
            self.assertEqual(results[0]['doc_ids'][0], '1')          # 'liquid fuel rockets' -> doc 1
            self.assertEqual(results[1]['doc_ids'], [])               # empty query: no docs, still a valid record
            self.assertEqual(results[1]['status'], 'no_answer')
            self.assertEqual(len(read_jsonl(traces / 'q2.jsonl')), 3)  # all stages logged even when empty

@needs_corpus
class RealEndToEnd(unittest.TestCase):
    def test_run_sh_dev_matches_evaluate(self):
        ensure_index()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'dev_e2e'
            env = dict(os.environ, PYTHON=sys.executable)
            proc = subprocess.run(['bash', 'run.sh', '--split', 'dev', '--output', str(out)], cwd=ROOT, env=env,
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
            self.assertIn('"valid": true', (Path(str(out) + '_logs') / '05_check.log').read_text())
            self.assertEqual(len(read_jsonl(out / 'results.jsonl')), 50)
            self.assertEqual(len(list((out / 'traces').glob('*.jsonl'))), 50)
            ref = json.loads((out / 'metrics.json').read_text())          # written by evaluate.py
            rep = json.loads((out / 'report' / 'metrics.json').read_text())  # written by make_report_data.py
            for k in ('gold_hit_at_1', 'gold_hit_at_5', 'gold_hit_at_10', 'evidence_recall_at_10'):
                self.assertEqual(ref[k], rep[k])
            info = json.loads((out / 'run_info.json').read_text())
            self.assertEqual((info['method_type'], info['model'], info['mode']), ('retrieval', None, 'coursework'))
            self.assertIn('config_sha256', info)
            # refuses to reuse a non-empty output dir
            again = subprocess.run(['bash', 'run.sh', '--split', 'dev', '--output', str(out)], cwd=ROOT, env=env,
                                   capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertTrue((out / 'results.jsonl').exists())

if __name__ == '__main__':
    unittest.main()
