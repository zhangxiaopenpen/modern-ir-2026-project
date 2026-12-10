# Data Model

## Index artefact `index_cache/<key>/`

| File | Content |
|---|---|
| `meta.json` | n_docs, n_terms, avg field lengths, build seconds, bytes, tokenizer/fields config, library versions |
| `doc_ids.npy` | `<U` array, corpus order (`documents.jsonl`) |
| `vocab.npy` | sorted `S` (utf-8 bytes) array of terms; memory-mapped, binary-searched |
| `{body,head}_indptr.npy` / `_indices.npy` / `_tf.npy` | CSR (term × doc) postings: row pointers (int64), doc indices (int32), tf (int32); memory-mapped |
| `{body,head}_len.npy` | int32 token counts per doc |

(df per field is the row length `indptr[t+1]-indptr[t]`; no separate df file. Plain `.npy` instead of `.npz` so that
arrays can be memory-mapped — implementation deviation recorded in analysis.md.)

Index key = `sha256(documents.jsonl bytes) + sha256(tokenizer-config)` truncated to 16 hex chars.

## `configs/baseline.json`

```json
{
  "method_label": "bm25-2field-v1",
  "tokenizer": {"lowercase": true, "min_len": 2, "max_len": 40, "stopwords": "builtin-en-v1", "stem": true},
  "fields": {"head_chars": 1000, "include_url": true},
  "bm25": {"k1": 1.2, "b": 0.75, "w_body": 1.0, "w_head": 1.0, "query_tf": "binary", "top_k": 10, "max_query_terms": null},
  "evidence": {"quote_docs": 5, "quote_chars": 500, "min_chars": 20, "max_chars": 1200},
  "tuned_on": "train", "tuning_report": "docs/tuning_train.json"
}
```

(values above are the pre-tuning defaults; the frozen values written by `tune_bm25.py` are in `configs/baseline.json`)

## Result record, trace event, run_info

Exactly as `SPEC.md` ("逐题结果", "逐题运行日志", "结果目录与运行元数据"). Extra `run_info.json` keys added by
`finalize_run.py`: `config_sha256`, `index_key`, `index_build_seconds`, `index_bytes`, `library_versions`.
