# Contract: CLI

```bash
bash run.sh [--split dev|test|train] [--output DIR] [--label LABEL]
```

| Item | Behaviour |
|---|---|
| Default | `--split dev`, `--output output/<split>_<timestamp>`, label from `configs/baseline.json` |
| Exit code | 0 only if every stage succeeded and `check_results.py --submission` reported `valid: true` |
| Outputs | `<DIR>/{run_info.json,results.jsonl,traces/,questions.jsonl}`; `<DIR>/report/` for train/dev; logs in `<DIR>_logs/` |
| Refuses | non-empty `--output` |
| Test split | no labels read, no `evaluate.py` |

```bash
python scripts/build_index.py [--config configs/baseline.json] [--force]
python scripts/tune_bm25.py   [--split train]            # train only; refuses dev/test
python scripts/make_report_data.py --run-dir DIR [--split dev]
```
