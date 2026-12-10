"""Course adapter: solve(question, tools, config) -> BM25 baseline in ir_baseline/pipeline.py.

Method: deterministic two-field BM25 (head = URL + leading text, body = full text) over a prebuilt index,
top-10 documents, one verbatim best-matching passage per top-5 document as evidence. No model, no labels,
no network. The answer is left empty and status is `no_answer` (see specs/001-baseline-retrieval/spec.md).
"""
from ir_baseline.pipeline import solve_question

def solve(question, tools, config):
    return solve_question(question, tools, config)
