# Contract: `agent.solution.solve(question, tools, config)`

**Input**: `question = {"id": str, "question": str}`; `tools` = `CorpusTools(method_type="retrieval")`;
`config` = runner config (`method_type="retrieval"`, `model=None`, `limits`).

**Output** (dict):

| Key | Rule |
|---|---|
| `answer` | `""` unless FR-009 rule fires |
| `doc_ids` | ≤10 unique str ids, descending score, ⊆ ids surfaced in trace |
| `evidence` | ≤5 `{doc_id, text}`; `doc_id ∈ doc_ids`; `text` exact substring, 20–1200 chars |
| `status` | `ok` (only with extracted answer) or `no_answer` |
| `usage` | `model_input_tokens=0`, `model_output_tokens=0`, `token_notes="No model used."` |

**Must not**: open label files, use network, call a model, mutate global state between questions, catch and hide
exceptions (let `run.py` record `error`).

**Trace**: ≥2 `retrieval` events (`bm25_search`, `evidence_select`), `tool_calls` = 0.
