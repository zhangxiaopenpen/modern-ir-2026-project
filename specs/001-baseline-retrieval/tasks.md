# Tasks: Baseline Retrieval Pipeline (BM25)

**Input**: `/specs/001-baseline-retrieval/` (spec.md, plan.md, research.md, data-model.md, contracts/)

**Tests**: Requested by the spec (FR-012). Write tests first, confirm they fail, then implement.

**Format**: `[ID] [P?] [Story] Description` — `[P]` = parallelisable (different files).
Each task ends with its acceptance check; `→ FR/SC` shows spec coverage.

## Phase 1: Setup

- [x] T001 Pin dependencies in `requirements.txt` (numpy, scipy, PyStemmer; versions from env `ir2026`) → FR-011
- [x] T002 [P] Write project `README.md` skeleton (install, run, outputs, third-party credits, group changes) and keep course copy as `COURSE_README.md` → FR-011
- [x] T003 [P] Create package skeleton `ir_baseline/__init__.py`, `scripts/`, empty `configs/baseline.json` with defaults from data-model.md → FR-002
- [x] T004 Run `verify_data.py --full` and course unit tests to record the starting baseline → SC-005

## Phase 2: Foundational (blocks all stories)

- [x] T005 [P] `ir_baseline/config.py`: load/validate `configs/baseline.json`, compute `config_sha256` → FR-002
- [x] T006 [P] Tests `tests/test_tokenize.py` (lowercasing, punctuation, digits, stop-words, stemming toggle, long-token drop) — must fail first
- [x] T007 `ir_baseline/tokenize.py` to pass T006 → FR-002
- [x] T008 [P] Tests `tests/test_bm25.py` on a synthetic toy corpus (hand-computed scores, tie-break by doc_id, empty query) — must fail first (label as *synthetic*)
- [x] T009 `ir_baseline/index.py` (build/load/key, memory-mapped load) and `ir_baseline/bm25.py` (two-field scoring, deterministic top-k) to pass T008 → FR-002, FR-003
- [x] T010 `scripts/build_index.py` CLI; build the real index, record build seconds / bytes / load seconds → FR-003, SC-004

**Checkpoint**: index builds; toy tests pass.

## Phase 3: User Story 2 — Retrieve gold in top 10 (P1) 🎯

**Goal**: ranked ≤10 docs per question; params tuned on train.

**Independent Test**: `evaluate.py` on dev prints Hit@1/5/10, EvidenceRecall@10; Hit@10 > keyword demo.

- [x] T011 [P] [US2] `tests/test_determinism.py`: same question twice → identical doc_ids and scores → SC-003
- [x] T012 [US2] `scripts/tune_bm25.py`: grid on **train** labels only (refuses dev/test), writes `docs/tuning_train.json` and updates `configs/baseline.json`; the script is the only retrieval-side reader of train labels → FR-002, spec US2.3
- [x] T013 [US2] Run tuning; freeze `configs/baseline.json`; commit with the tuning report → spec US2.3
- [x] T014 [P] [US2] `scripts/baseline_demo_eval.sh`: run course `examples.keyword_agent` on dev (output to `output/dev_demo`), evaluate → SC-002 lower bound

## Phase 4: User Story 3 — Verbatim evidence & honest status (P2)

- [x] T015 [P] [US3] `tests/test_evidence.py`: quote is exact substring, 20–1200 chars, never empty for non-trivial doc, handles short doc / no query terms / unicode → FR-005
- [x] T016 [US3] `ir_baseline/evidence.py` (sentence split, windowing, best passage) → FR-005
- [x] T017 [US3] `ir_baseline/pipeline.py` + `agent/solution.py`: tokenise → search → evidence; `record_retrieval` for each stage; `status=no_answer`; usage tokens 0 → FR-001, FR-004, FR-009
- [x] T018 [US3] `tests/test_pipeline_integration.py`: run `run.py --limit 3` on dev through the real runner in a temp dir, then `check_results.py --questions <out>/questions.jsonl` (partial-run validation; `--submission` is forbidden with `--questions`) → FR-001, FR-004, FR-005

## Phase 5: User Story 1 — One command, valid submission (P1) 🎯

**Independent Test**: `bash run.sh --split dev --output output/dev_v1` exits 0 and prints `"valid": true`.

- [x] T019 [US1] `scripts/finalize_run.py`: append `config_sha256`, `index_key`, build time/size, library versions to `run_info.json` (atomic write) → Constitution V
- [x] T020 [US1] `run.sh`: verify → index (if absent) → `run.py` → finalize → `check_results.py --submission` → (non-test) `evaluate.py` + report data; non-empty output refused; `set -euo pipefail` → FR-007
- [x] T021 [P] [US1] `tests/test_no_label_access.py`: static scan of `ir_baseline/`, `agent/solution.py`, `run.sh` for `_labels`; `tune_bm25.py` allowlisted for `train_labels` only → FR-006, SC-006
- [x] T022 [US1] Execute `bash run.sh --split dev --output output/dev_v1`; fix until valid and `Hit@10` reported → SC-001, SC-002

## Phase 6: User Story 4 — Failures kept (P2)

- [x] T023 [P] [US4] `tests/test_failure_paths.py`: with a stub agent module via the real runner: raising solve → `error`; sleeping solve with shortened `max_seconds` copy → `timeout`; empty query → `no_answer`; 1 record + 1 trace each → spec US4.1–2
- [x] T024 [P] [US4] Test asserting `configs/default.json` equals the course limits (no relaxation) → spec US4.3
- [x] T025 [US4] Make any fixes found (e.g. guard against stop-word-only queries, max query length) → FR-008

## Phase 7: User Story 5 — Report artefacts (P3)

- [x] T026 [US5] `scripts/make_report_data.py`: `metrics.json`, `per_query.csv` (rank of first gold, status, seconds), `cost.json` (build time, index size, mean/median/max seconds, peak RSS), `failure_taxonomy.json` → FR-010
- [x] T027 [US5] Same script: deterministic `cases.md` (≥2 successes, ≥2 failures; query, top-10 with GOLD marks, quotes, trace summary) → spec US5.3
- [x] T028 [US5] Test: `metrics.json` equals `evaluate.py` output on the dev run → SC-007

## Phase 8: Polish & Acceptance

- [x] T029 Re-run dev twice and diff `doc_ids` (determinism) → SC-003
- [x] T030 Run the full unit test suite → SC-005
- [x] T031 Run `bash run.sh --split test --output output/test_final` **once**, config frozen; confirm `valid: true` (no score available locally) → SC-001
- [x] T032 Write `analysis.md` (cross-artefact consistency: each FR/SC → evidence, deviations, known weaknesses) and tick `quickstart.md`
- [x] T033 Final README pass; `git status` shows no corpus/labels/outputs/keys staged → Constitution Additional Constraints

## Dependencies

- Setup → Foundational → (US2 ∥ US3) → US1 → US4 → US5 → Polish.
- T017 depends on T007, T009, T016; T020 depends on T010, T017, T019; T022 depends on T013, T020.
- T031 only after T013 (config frozen) and T029–T030 pass.

## MVP

Phases 1–5 deliver a valid dev submission with measured Hit@10; Phases 6–8 harden and document it.
