# Research & Decisions: Baseline Retrieval

| # | Decision | Rationale | Alternatives rejected |
|---|---|---|---|
| R1 | Lexical BM25, no model | Course states models/training are not required; deterministic, zero token cost, 10k docs is small; honest baseline for later bonus comparison | Dense/hybrid/rerank → bonus scope; agent/DCI → needs LLM, budget complexity |
| R2 | Own BM25 on `scipy.sparse`, not `rank_bm25`/`bm25s`/Lucene | Need two-field scoring, deterministic tie-breaks, memory-mapped fast load in a fresh process per question, and full control for tuning; ~100 lines; fewer deps | `rank_bm25` (slow, pure python, single field), Pyserini/Lucene (JVM dependency, heavy), `bm25s` (extra dep, less control) |
| R3 | Index cached on disk, loaded per question | `run.py` uses `spawn` per question, so in-process caches do not survive; index build is allowed ahead of queries but must be reported | Rebuild per query (too slow ≈ minutes × 50), global server (outside runner's isolation) |
| R4 | Two fields (head = URL + first chars, body = all) | Many BrowseComp questions describe entity names that appear in titles/URLs; documents.jsonl URL is corpus metadata, not a label | Single field (lower recall on title matches); BM25F with per-field length norm combined in one tf (more complex; later bonus) |
| R5 | Snowball English stemmer (`PyStemmer`) + embedded stop-word list | Standard, deterministic, tiny; stemming toggle is tuned on train | NLTK (heavy download), no stemming (kept as grid option) |
| R6 | Evidence = best sentence-window passage per top-5 doc | Guarantees verbatim substring and 20–1200 chars; cheap; the course only checks format, semantics reviewed in cases | LLM extraction (model), fixed first-N chars (poor evidence) |
| R7 | `status=no_answer`, `answer=""` | Without a reader model, guessing an answer is fabrication; spec lets us return docs + evidence with `no_answer` | Heuristic answer extraction (unreliable; kept optional via FR-009 if it validates on train) |
| R8 | Tune on train, report on dev | Labels for train are explicitly allowed for tuning; dev for configuration confirmation | Tune on dev (allowed for selection, but would make dev numbers optimistic), test (forbidden) |
| R9 | Deterministic ties by `doc_id` | Reproducibility (Constitution V) | Insertion order (depends on file order) |
| R10 | Report data from scripts | Prevent hand-typed numbers (Constitution V) | Manual copying |

## Open questions carried to implementation

- Vocabulary size / index load time with memory-mapped `U` arrays: measure; fall back to a hashed term id
  table if load > 5 s.
- Whether long questions benefit from query-term capping (top-N idf terms): include `max_query_terms` in
  the grid only if train shows a gain.
