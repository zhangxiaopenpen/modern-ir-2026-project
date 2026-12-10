"""Tokenisation: Unicode alphanumeric runs, casefold, built-in English stop-words, Snowball stemming.

Deterministic and dependency-light (PyStemmer only when ``stem`` is true). The same function is used
for indexing and for queries so that both sides agree.
"""
from __future__ import annotations
import re
import unicodedata

_TOKEN = re.compile(r'[^\W_]+', re.UNICODE)

# 'builtin-en-v1': a conventional English stop-word list (frozen; changing it changes the index key).
STOPWORDS = frozenset('''
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not of off on once
only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves also however whose
'''.split())

_STEMMER = None
_STEM_CACHE: dict[str, str] = {}

def _stem(token: str) -> str:
    global _STEMMER
    cached = _STEM_CACHE.get(token)
    if cached is not None:
        return cached
    if _STEMMER is None:
        import Stemmer  # PyStemmer
        _STEMMER = Stemmer.Stemmer('english')
    stemmed = _STEMMER.stemWord(token)
    if len(_STEM_CACHE) < 2_000_000:
        _STEM_CACHE[token] = stemmed
    return stemmed

def analyze(text: str, cfg: dict) -> list[str]:
    """Return the token list (with repeats, in order) for ``text``.

    cfg keys: min_len, max_len (character counts, applied before stemming), stopwords
    ('builtin-en-v1' or None), stem (bool).
    """
    min_len, max_len = cfg.get('min_len', 2), cfg.get('max_len', 40)
    use_stop = cfg.get('stopwords') == 'builtin-en-v1'
    do_stem = bool(cfg.get('stem', True))
    out = []
    for tok in _TOKEN.findall(unicodedata.normalize('NFKC', text).casefold()):
        if not min_len <= len(tok) <= max_len:
            continue
        if use_stop and tok in STOPWORDS:
            continue
        out.append(_stem(tok) if do_stem else tok)
    return out
