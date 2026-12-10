"""Helpers for tests backed by the real course corpus (skipped when the corpus is not present)."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HAVE_CORPUS = (ROOT / 'corpus' / 'documents.jsonl').exists() and (ROOT / 'datas' / 'dev_labels.jsonl').exists()
needs_corpus = unittest.skipUnless(HAVE_CORPUS, 'course corpus/labels not present (model-backed tests need real data)')

def ensure_index():
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'build_index.py')], check=True, capture_output=True, cwd=ROOT)
