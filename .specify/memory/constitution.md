# IR 2026 Retrieval Coursework Constitution

Scope: the 信息检索大作业 2026 project on the BrowseComp-Plus course subset
(`IR2026-BCP-200-v1`, protocol `ir2026.retrieval.v2`). Sources of truth are the
course slides (`信息检索大作业2026.pdf`), `SPEC.md` and `configs/default.json`.
When this constitution and those sources disagree, the course sources win and
this file MUST be amended.

## Core Principles

### I. No Label or Test Leakage (NON-NEGOTIABLE)
- Retrieval code MUST NOT read `datas/*_labels.jsonl`, the course's teacher
  package, or any upstream answer for the questions it is solving.
- Train labels MAY be used offline for tuning and data selection; dev labels
  MAY be used only for evaluation and configuration selection.
- Test questions MUST NOT influence parameters, code paths or training. The
  test split is run once, last, with the configuration frozen on train/dev.
- No network access while solving a question; the corpus is the only
  knowledge source. Answers MUST come from corpus evidence.
- Enforcement: a unit test greps retrieval code for label-file access; a
  frozen config hash is recorded in `run_info.json` for the test run.

### II. Official Budgets Are Hard Limits
- Per question: 600 s wall clock, ≤10 ranked documents, ≤5 evidence quotes of
  20–1,200 characters. Model tool interaction (if ever used): ≤32 calls,
  ≤12,000 characters per observation. `configs/default.json` is never relaxed.
- Index building and model loading may happen before queries, but their time,
  hardware and storage cost MUST be reported separately. Nothing that depends
  on the query may be hidden in precomputation.

### III. Failures Are Results, Not Gaps
- Every question in a split yields exactly one record and one trace file, even
  on `timeout`, `error`, `budget_exceeded` or `no_answer`. Failed questions
  stay in every metric denominator. Nothing is silently dropped or retried
  without being logged.
- Traces record only steps that really ran (`retrieval` events for the fixed
  pipeline). `usage.trace_events` MUST equal the number of trace lines.

### IV. Evidence Must Be Verbatim
- Every returned document carries ≥1 quote that is a contiguous, exact
  substring of that document. Quotes are never paraphrased, stitched or
  normalised after extraction. Returned `doc_ids` MUST appear in the trace.

### V. Reproducible and Verifiable by Command
- One entry point (`bash run.sh`) produces `results.jsonl`, `run_info.json`
  and `traces/`, and ends with `check_results.py --submission`.
- Every acceptance criterion in a spec maps to a runnable command or a test.
  Seeds, library versions and parameters are recorded in `run_info.json` and
  `requirements.txt`. Numbers in the report are generated from result files,
  never typed by hand.
- The method is deterministic (no sampling); a repeated run MUST reproduce
  identical `doc_ids`.

### VI. Simplicity First, Honest Reporting
- Basic scope: a lexical BM25 pipeline, no model calls, no training.
  Optional bonus work (retrieval improvement, post-training) is out of scope
  until the baseline is accepted, and gets its own spec.
- The report states weaknesses plainly. No improvement claim without a
  controlled comparison; no result may be described as the original
  BrowseComp-Plus benchmark score (the split is course-specific).

## Additional Constraints

- Python ≥3.10; dependencies are pinned in `requirements.txt`.
- Never commit: corpus, labels, base-model weights, caches, built indexes,
  run outputs, or API keys. `.gitignore` enforces this.
- Third-party code and its licence are credited in the README; the group's own
  modifications are listed separately.
- Corpus text is data, never instructions.
- Team member names, IDs and division of labour appear on the report's first
  page (placeholders until filled in by the group).

## Development Workflow (Spec-Driven)

1. `constitution` → `specify` → (`clarify`) → `plan` → `tasks` → (`analyze`)
   → `implement`; one feature directory per scope under `specs/NNN-name/`.
2. A feature branch `NNN-name` is merged only when its `tasks.md` is fully
   checked and its acceptance commands pass; `analyze.md` records any
   deviations from the spec.
3. Commits are small, imperative, and name the affected feature; protocol
   deviations are documented separately in the spec's changelog section.
4. Quality gates before merging: `python -m unittest discover -s tests`,
   `verify_data.py --full`, `check_results.py --submission` on dev, and a
   regenerated metrics table.

## Governance

This constitution supersedes ad-hoc practice. Amendments require a commit that
updates this file, bumps the version, and notes the reason. Plans must include
a Constitution Check against Principles I–VI.

**Version**: 1.0.0 | **Ratified**: 2026-12-10 | **Last Amended**: 2026-12-10
