"""Synthetic unit tests for verbatim evidence selection."""
import unittest
from ir_baseline.evidence import best_passage

LIM = {'quote_chars': 120, 'min_chars': 20, 'max_chars': 1200}
TEXT = ('Intro sentence about nothing in particular here. Rockets use liquid fuel and oxygen to fly. '
        'Another unrelated sentence follows after that one. The garden is quiet. ' * 3)

class EvidenceTests(unittest.TestCase):
    def check(self, text, terms, weights=None):
        span = best_passage(text, terms, weights or {t: 1.0 for t in terms}, LIM)
        if span is None:
            return None
        s, e = span
        quote = text[s:e]
        self.assertIn(quote, text)
        self.assertGreaterEqual(len(quote), LIM['min_chars'])
        self.assertLessEqual(len(quote), LIM['max_chars'])
        self.assertEqual(quote, quote.strip())
        return quote

    def test_picks_matching_sentence(self):
        quote = self.check(TEXT, ['rocket', 'fuel'])
        self.assertIn('liquid fuel', quote)

    def test_no_terms_still_returns_valid_quote(self):
        self.assertIsNotNone(self.check(TEXT, ['zzzz']))

    def test_short_document(self):
        self.assertIsNone(best_passage('too short', ['short'], {'short': 1.0}, LIM))
        self.assertIsNotNone(self.check('This is exactly long enough to be quoted.', ['quot']))

    def test_unicode_and_long_sentence_cut(self):
        text = 'Zürich ' + ('é' * 3000) + ' end'
        quote = self.check(text, ['zürich'])
        self.assertLessEqual(len(quote), LIM['quote_chars'] + 5)

    def test_whitespace_only(self):
        self.assertIsNone(best_passage('   \n\n  ', ['a'], {'a': 1.0}, LIM))

if __name__ == '__main__':
    unittest.main()
