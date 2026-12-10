# Feature Specification: Baseline Retrieval Pipeline (BM25)

**Feature Branch**: `001-baseline-retrieval`

**Created**: 2026-12-10

**Status**: Draft (awaiting acceptance)

**Input**: User description: "Implement the basic coursework: a retrieval method over the 10,000-document
IR2026-BCP-200-v1 corpus that returns ≤10 ranked documents, a short answer (or an honest `no_answer`)
and verbatim evidence for every question; batch-run through one entry point, pass `check_results.py
--submission`, evaluate on dev, and produce everything the report needs. Bonus work is out of scope."

Course sources: `信息检索大作业2026.pdf` (slides 1–21), `SPEC.md`, `README.md` (course copy, kept as
`COURSE_README.md`), `configs/default.json`.

## Scope

In scope — the 30-point base grade:

| Grade item | Points | What this feature delivers |
|---|---:|---|
| System implementation | 12 | Retrieval flow, budget control, exception handling, logs, run entry point |
| Experimental effect | 8 | GoldHit@10 on test (6 × Hit@10) + a fully valid submission (2) |
| Experiment report | 10 | Inputs the report needs: metrics, cost, cases, failure taxonomy, reproduction |

Out of scope: retrieval-improvement bonus (dense/hybrid/rerank), post-training bonus, any model call,
any model training. These get separate specs only after this feature is accepted.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - One command produces a valid submission (Priority: P1)

A grader (or a group member) clones the repo, places the course data, runs `bash run.sh`, and gets a
complete, checked result directory for a split without touching any code.

**Why this priority**: This is what gets graded (system implementation, run entry point, submission
validity, 2 of the 8 effect points). Everything else is useless if this fails.

**Independent Test**: `bash run.sh --split dev --output output/dev_v1` ends with exit code 0 and the
line `"valid": true` from `check_results.py --submission`.

**Acceptance Scenarios**:

1. **Given** the course corpus and datas are in place and dependencies installed, **When** the user runs
   `bash run.sh --split dev`, **Then** a new directory contains `run_info.json`, `results.jsonl` with exactly
   50 records and `traces/<id>.jsonl` for all 50 ids, and `check_results.py --submission` reports valid.
2. **Given** the index cache does not exist, **When** `run.sh` starts, **Then** the index is built once
   (time and size reported separately) and reused on later runs.
3. **Given** the output directory is non-empty, **When** `run.sh` runs, **Then** it refuses and prints the
   reason instead of overwriting earlier results.
4. **Given** `--split test`, **When** run, **Then** no label file is opened (labels for test do not exist
   in the student package) and `evaluate.py` is not invoked.

---

### User Story 2 - Retrieve the gold document in the top 10 (Priority: P1)

For each question, the system returns up to 10 distinct corpus documents ranked by relevance, produced by a
deterministic lexical ranking (BM25) with parameters chosen on train, confirmed on dev.

**Why this priority**: GoldHit@10 is the main metric (6 of 8 effect points).

**Independent Test**: `python evaluate.py --split dev --run-dir output/dev_v1` prints Hit@1/5/10 and
EvidenceRecall@10; Hit@10 is strictly higher than the course keyword demo on the same questions.

**Acceptance Scenarios**:

1. **Given** a question, **When** solved, **Then** `doc_ids` has ≤10 unique ids, all present in the corpus,
   ordered by descending score, and each appears in the trace.
2. **Given** the same question run twice, **When** compared, **Then** `doc_ids` are identical.
3. **Given** parameter grids (e.g. k1, b, field weights, stemming), **When** tuned, **Then** the selection
   uses train labels only and the chosen config is frozen in `configs/baseline.json` before dev/test runs.
4. **Given** a retrieval stage ran, **When** the trace is read, **Then** it contains `retrieval` events
   (tokenisation/query terms, BM25 top-k with scores, evidence selection) and zero `model_tool` events.

---

### User Story 3 - Verbatim evidence and honest status (Priority: P2)

Every non-empty result includes ≤5 quotes (20–1,200 chars) copied verbatim from the returned documents. When
the system cannot determine an answer it says `no_answer` rather than inventing one.

**Why this priority**: Quote validity is checked by `check_results.py` (and the other 2 of 8 effect points);
semantic support is judged in the report's case analysis.

**Independent Test**: `check_results.py` reports no `evidence quote does not match source text` or
`retrieved documents require at least one evidence quote` errors.

**Acceptance Scenarios**:

1. **Given** a ranked list, **When** evidence is selected, **Then** each quote is the best-matching passage
   (by query-term density) of a returned document, cut on sentence/whitespace boundaries, and is a
   byte-for-byte substring of the source.
2. **Given** no reliable answer extraction (no model), **When** the result is built, **Then** `status` is
   `no_answer` with `answer: ""` unless a deterministic extraction rule fires (see FR-009), and the
   retrieved documents and quotes are still returned.
3. **Given** a document shorter than 20 characters or a question with no scoring terms, **When** solved,
   **Then** the record is still emitted with a defined status (never an exception to the caller).

---

### User Story 4 - Budgets, timeouts and failures are kept, not hidden (Priority: P2)

A slow, crashing or over-budget question still yields a record and trace. The batch never aborts and never drops
a question.

**Why this priority**: Constitution III; the slides say failure/timeout/empty results stay in the denominator.

**Independent Test**: unit/integration tests inject a crash, a sleep past a (shortened) timeout and an empty
query, and assert 1 record + 1 trace per question with statuses `error`, `timeout`, `no_answer`.

**Acceptance Scenarios**:

1. **Given** `solve()` raises, **When** run by `run.py`, **Then** a record with `status=error` exists and
   evaluation counts it as Hit=0.
2. **Given** the time limit is exceeded, **When** the runner kills the worker, **Then** `status=timeout`,
   partial trace preserved, `tool_calls_complete=false`.
3. **Given** every limit in `configs/default.json`, **When** the method runs, **Then** no limit is relaxed
   (a test asserts the config file is unchanged versus the course copy).

---

### User Story 5 - Report-ready artifacts (Priority: P3)

After a run, scripts generate the numbers, cost table and case-study inputs the report needs, so no number
in the report is typed by hand.

**Why this priority**: The report is 10 points; it requires full dev metrics, time/resource cost, ≥4 cases
(successes and failures) and failure-cause classification (not found / evidence missed / misunderstood / budget).

**Independent Test**: `python scripts/make_report_data.py --run-dir output/dev_v1` writes
`output/dev_v1/report/` with `metrics.json`, `per_query.csv`, `cost.json`, `failure_taxonomy.json`,
`cases.md`; re-running yields identical files.

**Acceptance Scenarios**:

1. **Given** a dev run, **When** the script runs, **Then** metrics equal those printed by `evaluate.py`.
2. **Given** each dev question, **When** classified, **Then** it gets exactly one category: `hit@1`, `hit@2-10`,
   `gold_ranked_11-100`, `gold_beyond_100`, or `non-ok status`, using only post-hoc labels.
3. **Given** the cases script, **When** run, **Then** it selects ≥2 successes and ≥2 failures
   deterministically and prints query, top-10 with GOLD markers, quotes, and trace summary.
4. **Given** index build and per-query runs, **When** reported, **Then** build time, index size,
   mean/median/max per-query seconds, CPU/GPU (none), and peak RSS are listed separately.

---

### Edge Cases

- Questions are long, obfuscated multi-constraint paragraphs (hundreds of tokens): query processing must stay
  well under 600 s and not blow up on stop-word-only or non-ASCII input.
- Documents up to ~4.2 M characters: index and evidence selection must not load the whole corpus per question
  into memory repeatedly; spawn-per-question means index load time counts against every question.
- Documents with a front-matter header (`title:`, `author:`) vs. raw scraped pages without one.
- Ties in BM25 score: broken deterministically by `doc_id`.
- Gold document missing from the top 10 but present in top 100: reported as a distinct failure class.
- Evidence quote must survive `text in corpus.text(doc_id)` — no whitespace normalisation of the returned
  string.
- Labels must never be touched when running `--split test`.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST implement `agent.solution.solve(question, tools, config)` returning
  `answer`, `doc_ids`, `evidence`, `status`, `usage` per `SPEC.md`.
- **FR-002**: The system MUST rank documents with a deterministic BM25 over a prebuilt inverted index,
  with documented tokenisation, stop-words, stemmer and parameters (all in `configs/baseline.json`).
- **FR-003**: The index MUST be built by a separate script (`scripts/build_index.py`), cached under
  `index_cache/`, keyed by a hash of corpus manifest + config, and loaded read-only per question.
- **FR-004**: The system MUST record each executed step via `tools.record_retrieval(...)`; trace
  `doc_ids` MUST cover every returned document. `method_type` is `retrieval`, `model` is `null`.
- **FR-005**: The system MUST return ≤10 unique documents, ≤5 quotes of 20–1,200 chars, each verbatim.
- **FR-006**: The system MUST NOT open `datas/*_labels.jsonl`, make network calls, or call a model.
- **FR-007**: `run.sh` MUST (a) verify data, (b) build the index if absent, (c) run `run.py` with
  `--method-type retrieval --method-label <label>`, (d) run `check_results.py --submission`, (e) for
  train/dev run `evaluate.py`; it MUST fail loudly (non-zero exit) on any step failure.
- **FR-008**: Failures, timeouts and empty results MUST be recorded (handled by `run.py`; our code MUST
  not swallow exceptions into fake `ok` records).
- **FR-009**: `status=ok` MAY be used only if a deterministic, documented extraction rule yields a non-empty
  answer string present in a returned quote; otherwise `no_answer`. (Baseline default: `no_answer`;
  see Clarifications.)
- **FR-010**: `scripts/make_report_data.py` MUST derive all report numbers from result files + dev labels.
- **FR-011**: `requirements.txt` MUST pin versions; `README.md` MUST document install, config, run,
  expected outputs, third-party code and group changes.
- **FR-012**: Tests (`tests/test_*.py`, standalone `unittest`) MUST cover tokenisation, BM25 scoring on a
  toy corpus, evidence verbatim-ness, determinism, no-label-access, and failure-path preservation.

### Key Entities

- **Question**: `{id: str, question: str}`; ids are never renumbered.
- **Document**: corpus entry `{doc_id, path, url, chars, sha256}` with raw text in `corpus/docs/`.
- **Index**: tokenised, stemmed inverted index (title/URL field + body field) with idf and doc lengths;
  an on-disk artefact, not committed.
- **Result record**: `{id, answer, doc_ids, evidence, status, usage}`.
- **Trace event**: `{id, seq, event_type, tool, arguments, output, doc_ids, error, elapsed_ms, output_chars}`.
- **Run info**: method label, config hash, library versions, limits, seed (none needed; deterministic).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `bash run.sh --split dev` and `--split test` each finish with `check_results.py --submission`
  `valid: true`, 50/50 records, 50/50 traces.
- **SC-002**: Dev GoldHit@10 is strictly greater than the course `examples.keyword_agent` demo evaluated on
  the same 50 questions (a reproducible lower bound), and Hit@1/5/10 and EvidenceRecall@10 are all reported.
- **SC-003**: Two consecutive runs give identical `doc_ids` for all 50 questions.
- **SC-004**: Max per-question elapsed (including index load in the spawned worker) < 60 s on the reference
  machine, i.e. ≥10× margin under the 600 s limit.
- **SC-005**: `python -m unittest discover -s tests -v` passes, including the course's own tests.
- **SC-006**: `git grep -n "_labels"` over retrieval code finds no read of label files (only `evaluate`
  and report scripts, which are post-hoc).
- **SC-007**: Report data script regenerates `metrics.json` that matches `evaluate.py` output exactly.

## Clarifications

Answered during specification (the group delegated these decisions; recorded for acceptance review):

- Q: Use a model or training in the base submission? → **No.** The course says neither is required; the
  baseline is a pure lexical pipeline, `model: null`, token counts 0, `tool_calls = 0`.
- Q: Produce an answer string? → **Not by guessing.** Without a reader model, an extractive answer is
  unreliable; status is `no_answer` unless FR-009 holds. AnswerEM is auxiliary and not scored.
- Q: Which labels may tune parameters? → **Train labels** for grid search; dev only for the final
  confirmation/reporting; test never.
- Q: Which entry-point layout? → Method 1 (project runner): `agent/solution.py` + `run.py`, because it
  supplies timeouts, per-question isolation and trace validation for free.
- Q: Bonus tracks? → **Deferred.** No design decisions in this feature may depend on them.
- Q: Team info? → Placeholders in the report front page; to be filled by the group.

## Assumptions

- The course package (`corpus/`, `datas/`, labels) is placed at the repo root from the official
  `IR_2026_Project.rar`; it is not committed.
- Python ≥3.10 on a Linux CPU machine; dependencies limited to `numpy`, `scipy`, `PyStemmer` (pinned).
- Dev is the only split with labels used for reporting; test labels are held by the teachers.
- The runner's per-question `spawn` means the index must be quick to load (memory-mapped / `npz`).
- Hardware/time numbers in the report are measured on this group's machine and stated as such.
