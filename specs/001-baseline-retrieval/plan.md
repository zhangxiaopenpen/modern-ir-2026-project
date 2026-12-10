# Implementation Plan: Baseline Retrieval Pipeline (BM25)

**Branch**: `001-baseline-retrieval` | **Date**: 2026-12-10 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/001-baseline-retrieval/spec.md`

## Summary

A deterministic, model-free lexical retrieval pipeline: tokenise → stem → two-field BM25 (head + body) over a
prebuilt, disk-cached inverted index → top-10 → extract one verbatim best-matching passage per top-5 document
as evidence. It plugs into the course runner through `agent/solution.py`, is launched by `bash run.sh`, and is
validated by the course's own `check_results.py` / `evaluate.py`. Parameters are tuned on **train** only.
Rationale and alternatives are in [research.md](./research.md).

## Technical Context

**Language/Version**: Python 3.11 (project tools need ≥3.10); conda env `ir2026`

**Primary Dependencies**: `numpy`, `scipy` (sparse matrices), `PyStemmer` (Snowball English); everything else
is the course's stdlib-only code. Versions pinned in `requirements.txt`.

**Storage**: Index artefacts under `index_cache/<key>/` (`.npy`/`.npz`, not committed).

**Testing**: standalone `unittest` scripts in `tests/test_*.py` (course convention); synthetic toy-corpus tests
are labelled as synthetic, model/real-corpus evidence comes only from run outputs.

**Target Platform**: Linux CPU. No GPU, no network at query time.

**Project Type**: single project — Python library + CLI scripts, driven by the course runner.

**Performance Goals**: per-question wall time (incl. spawned-process import and index load) < 60 s; index
build in minutes; index load < 5 s.

**Constraints**: 600 s/question hard limit; ≤10 docs; ≤5 quotes of 20–1200 chars; `tool_calls = 0`;
no label/test access; deterministic output.

**Scale/Scope**: 10,000 docs, ~317 M characters, 200 questions (100/50/50 split).

## Constitution Check

| Principle | Gate | Status |
|---|---|---|
| I. No leakage | Retrieval package never imports/opens label files; test grep in `tests/test_no_label_access.py`; tuning script is the only place that reads *train* labels | PASS (by design) |
| II. Budgets | Uses `configs/default.json` untouched; per-question work bounded (index load + one sparse mat-vec + ≤5 doc reads) | PASS |
| III. Failures kept | Reuse `run.py` worker isolation; solution does not catch-and-fake; integration test with crash/timeout | PASS |
| IV. Verbatim evidence | Quotes sliced from `tools.corpus.text(doc_id)` by offsets; asserted `quote in text` before returning | PASS |
| V. Reproducible | `run.sh` single entry; pinned deps; config hash recorded; determinism test (two runs identical) | PASS |
| VI. Simplicity | No model, no training, no bonus code | PASS |

Re-check after design: no violations → Complexity Tracking empty.

## Project Structure

### Documentation (this feature)

```text
specs/001-baseline-retrieval/
├── spec.md
├── plan.md              # this file
├── research.md          # decisions + alternatives
├── data-model.md        # index + record schemas
├── quickstart.md        # acceptance walkthrough
├── contracts/
│   ├── solve-contract.md
│   └── cli-contract.md
├── checklists/requirements.md
├── tasks.md
└── analysis.md          # written after implementation (deviations, evidence)
```

### Source Code (repository root)

```text
ir_baseline/                 # our retrieval library (no label access)
├── __init__.py
├── config.py                # load/validate configs/baseline.json, config hash
├── tokenize.py              # normalise, split, stop-words, stem
├── index.py                 # build_index(), load_index(), index key
├── bm25.py                  # two-field BM25 scoring, deterministic top-k
├── evidence.py              # passage segmentation, best-passage selection
└── pipeline.py              # solve_question(): glue + trace logging
agent/solution.py            # thin adapter: solve(question, tools, config)
configs/baseline.json        # frozen method parameters (tuned on train)
scripts/
├── build_index.py
├── tune_bm25.py             # train-only grid search → writes tuning report
├── finalize_run.py          # adds config hash/versions to run_info.json
├── make_report_data.py      # metrics/cost/failure taxonomy/cases from results
└── baseline_demo_eval.sh    # runs course keyword demo on dev for SC-002
run.sh                       # unified entry point
tests/
├── test_tokenize.py  test_bm25.py  test_evidence.py
├── test_pipeline_integration.py  test_no_label_access.py  test_determinism.py
└── (course tests kept: test_method_protocol.py, test_pipeline.py)
requirements.txt
README.md                    # our README (course one → COURSE_README.md)
```

**Structure Decision**: single-project layout. The course runner imports `agent.solution`, which delegates to
`ir_baseline` so the library is testable without the runner. Scripts under `scripts/` are offline tools.

## Design Notes

1. **Indexing** (`scripts/build_index.py`): read `corpus/documents.jsonl` order; for each doc build `head`
   field = URL tokens + first `head_chars` characters (title/front-matter) and `body` field = full text.
   Store CSR term×doc tf matrices (int32), per-field doc lengths, sorted vocabulary (numpy `U` array,
   memory-mapped), doc-id array. Index key = sha256(documents.jsonl manifest hash + tokenizer config).
2. **Scoring** (`bm25.py`): for each distinct query term t (with query-tf weight option), idf =
   `ln(1 + (N − df + 0.5)/(df + 0.5))`; per-field BM25 `idf·tf·(k1+1)/(tf + k1·(1−b+b·len/avglen))`;
   final = `w_body·BM25_body + w_head·BM25_head`; top-10 by `(-score, doc_id)`.
3. **Evidence** (`evidence.py`): read doc text through `tools.corpus.text`; split into sentences by
   regex on `[.!?]\s` / newlines; slide windows of ≤`quote_chars` (default 500) over sentences; score
   = Σ idf of distinct matched query terms (+ small bonus for compactness); choose argmax, ties by earliest
   offset; return exact slice `text[s:e]`; assert `20 ≤ len ≤ 1200` and substring.
4. **Logging**: `record_retrieval('tokenize', …)`, `('bm25_search', {query, top_k, params}, {hits}, ids,
   ms)`, `('evidence_select', {doc_ids}, {spans}, ids, ms)`.
5. **Result**: `status='no_answer'`, `answer=''` (Clarifications). `usage` carries
   `model_input_tokens=0`, `model_output_tokens=0`, `token_notes='No model used.'`.
6. **Tuning** (`tune_bm25.py`): grid over `k1∈{0.9,1.2,1.5,2.0}`, `b∈{0.4,0.6,0.75,0.9}`,
   `w_head∈{0,0.5,1,2}`, `stem∈{on,off}`, `query_tf∈{binary,count}`; metric = train Hit@10 (tie-break
   Hit@5, then Hit@1, then simpler config). Writes `configs/baseline.json` + `docs/tuning_train.json`.
7. **Entry point** (`run.sh`): `set -euo pipefail`; steps verify → build index (if absent) → `run.py` →
   `finalize_run.py` → `check_results.py --submission` → (non-test) `evaluate.py` + `make_report_data.py`.
   Args: `--split`, `--output`, `--label`.

## Complexity Tracking

No constitution violations to justify.
