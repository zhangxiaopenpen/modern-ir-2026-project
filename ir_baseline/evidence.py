"""Verbatim evidence selection: the best sentence-window passage of a document.

Returned spans index the original text, so ``text[s:e]`` is by construction an exact, contiguous substring.
"""
from __future__ import annotations
import re

from .tokenize import analyze

_SENT_END = re.compile(r'(?<=[.!?])\s+|\n+')

def _sentence_spans(text: str):
    spans, pos = [], 0
    for m in _SENT_END.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans

def _trim(text: str, s: int, e: int):
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e

def best_passage(text: str, query_terms: list[str], weights: dict, limits: dict, tcfg: dict | None = None):
    """Return (start, end) of the passage maximising the summed weight of distinct matched query terms.

    ``query_terms`` are already analysed (stemmed) terms; sentences are analysed with ``tcfg`` (default
    keeps stemming consistent with the index through the config passed by the pipeline).
    Windows consist of consecutive sentences up to ``quote_chars``; ties go to the earliest window.
    Returns None if the document has fewer than ``min_chars`` non-space characters.
    """
    qchars, minc, maxc = limits['quote_chars'], limits['min_chars'], limits['max_chars']
    tcfg = tcfg or {'min_len': 2, 'max_len': 40, 'stopwords': 'builtin-en-v1', 'stem': True}
    sents = [_trim(text, s, e) for s, e in _sentence_spans(text)]
    sents = [(s, e) for s, e in sents if e > s]
    if not sents:
        return None
    # Hard-split over-long sentences so that every unit fits the quote budget.
    units = []
    for s, e in sents:
        while e - s > qchars:
            cut = text.rfind(' ', s + qchars // 2, s + qchars)
            cut = cut if cut > s else s + qchars
            units.append((s, cut))
            s = cut
            while s < e and text[s].isspace():
                s += 1
        if e > s:
            units.append((s, e))
    qset = set(query_terms)
    unit_terms = [qset.intersection(analyze(text[s:e], tcfg)) if qset else set() for s, e in units]
    best, best_key = None, None
    for i in range(len(units)):
        s = units[i][0]
        matched, j, e = set(), i, units[i][1]
        while j < len(units) and units[j][1] - s <= qchars:
            e = units[j][1]
            matched |= unit_terms[j]
            j += 1
        # sorted(): set iteration order depends on PYTHONHASHSEED, which would change float rounding and
        # therefore tie-breaking between processes (found by the cross-process determinism test).
        score = sum(weights.get(t, 1.0) for t in sorted(matched))
        key = (score, -(e - s) if score else 0, -i)
        # larger score wins; for equal score prefer shorter window then earlier start
        if best_key is None or key > best_key:
            best, best_key = (s, e), key
    s, e = _trim(text, *best)
    if e - s < minc:  # too short: extend forward (or backward at the end of the document)
        e = min(len(text), s + minc)
        s = max(0, e - minc) if e - s < minc else s
        s, e = _trim(text, s, e)
        if e - s < minc:
            return None
    if e - s > maxc:
        e = s + maxc
    return s, e
