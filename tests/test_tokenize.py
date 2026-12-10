"""Synthetic unit tests for ir_baseline.tokenize."""
import unittest
from ir_baseline.tokenize import analyze, STOPWORDS

CFG = {'min_len': 2, 'max_len': 40, 'stopwords': 'builtin-en-v1', 'stem': True}

class TokenizeTests(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(analyze('Rockets, ROCKETS; rocket!', CFG), ['rocket', 'rocket', 'rocket'])

    def test_stopwords_removed(self):
        self.assertEqual(analyze('the cat and the hat', CFG), ['cat', 'hat'])
        self.assertIn('the', STOPWORDS)

    def test_digits_kept_single_chars_dropped(self):
        self.assertEqual(analyze('In 1997, a b 7.2 billion', dict(CFG, stem=False)), ['1997', 'billion'])

    def test_stem_toggle(self):
        self.assertEqual(analyze('running runs', dict(CFG, stem=True)), ['run', 'run'])
        self.assertEqual(analyze('running runs', dict(CFG, stem=False)), ['running', 'runs'])

    def test_long_tokens_dropped(self):
        self.assertEqual(analyze('x' * 41 + ' ok', dict(CFG, stem=False)), ['ok'])

    def test_unicode_and_empty(self):
        self.assertEqual(analyze('Café Zürich', dict(CFG, stem=False)), ['café', 'zürich'])
        self.assertEqual(analyze('', CFG), [])
        self.assertEqual(analyze('the of and', CFG), [])

if __name__ == '__main__':
    unittest.main()
