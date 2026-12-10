"""Static guard for Constitution I: retrieval code must not touch labels, the network or a model."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RETRIEVAL_FILES = sorted(ROOT.glob('ir_baseline/*.py')) + [ROOT / 'agent' / 'solution.py', ROOT / 'run.sh',
                                                           ROOT / 'scripts' / 'build_index.py', ROOT / 'scripts' / 'finalize_run.py']
FORBIDDEN_IMPORTS = re.compile(r'^\s*(?:import|from)\s+(requests|urllib|http|socket|httpx|aiohttp|openai|anthropic|torch|transformers)\b', re.M)

class NoLabelAccessTests(unittest.TestCase):
    def test_retrieval_code_never_mentions_labels(self):
        for path in RETRIEVAL_FILES:
            text = path.read_text(encoding='utf-8')
            self.assertNotRegex(text, r'_labels|gold_doc_ids|evidence_doc_ids', f'{path} references label data')

    def test_no_network_or_model_imports(self):
        for path in RETRIEVAL_FILES:
            self.assertIsNone(FORBIDDEN_IMPORTS.search(path.read_text(encoding='utf-8')), f'{path} imports network/model code')

    def test_tuning_reads_only_train_labels(self):
        text = (ROOT / 'scripts' / 'tune_bm25.py').read_text(encoding='utf-8')
        self.assertEqual(set(re.findall(r'(\w+)_labels\.jsonl', text)), {'train'})
        self.assertIn("args.split != 'train'", text)

    def test_report_script_cannot_target_test(self):
        text = (ROOT / 'scripts' / 'make_report_data.py').read_text(encoding='utf-8')
        self.assertIn("choices=['train', 'dev']", text)

if __name__ == '__main__':
    unittest.main()
