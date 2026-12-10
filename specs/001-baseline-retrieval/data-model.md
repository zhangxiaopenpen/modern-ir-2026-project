# Data Model

## Index artefact `index_cache/<key>/`

| File | Content |
|---|---|
| `meta.json` | key, tokenizer config, N docs, avg field lengths, build seconds, library versions |
| `doc_ids.npy` | `<U` array, corpus order (`documents.jsonl`) |
| `vocab.npy` | sorted `<U` array of terms |
| `df.npy` | int32 doc frequency per term (union of fields) |
| `body_tf.npz` | CSR, shape (n_terms, N), int32 tf in body |
| `head_tf.npz` | CSR, shape (n_terms, N), int32 tf in head (URL + leading text) |
| `body_len.npy`, `head_len.npy` | int32 token counts per doc |

Index key = `sha256(documents.jsonl bytes) + sha256(tokenizer-config)` truncated to 16 hex chars.

## `configs/baseline.json`

```json
{
  "method_label": "bm25-2field-v1",
  "tokenizer": {"lowercase": true, "min_len": 2, "max_len": 40, "stopwords": "builtin-en-v1", "stem": true},
  "fields": {"head_chars": 1000, "include_url": true},
  "bm25": {"k1": 1.2, "b": 0.75, "w_body": 1.0, "w_head": 1.0, "query_tf": "binary", "top_k": 10},
  "evidence": {"quote_docs": 5, "quote_chars": 500, "min_chars": 20, "max_chars": 1200},
  "tuned_on": "train", "tuning_report": "docs/tuning_train.json"
}
```

(values above are defaults until `tune_bm25.py` overwrites them)

## Result record, trace event, run_info

Exactly as `SPEC.md` ("逐题结果", "逐题运行日志", "结果目录与运行元数据"). Extra `run_info.json` keys added by
`finalize_run.py`: `config_sha256`, `index_key`, `index_build_seconds`, `index_bytes`, `library_versions`.
