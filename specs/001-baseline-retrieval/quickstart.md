# Quickstart / Acceptance Walkthrough

```bash
PY=/mnt/data/zhangpengyue/envs/ir2026/bin/python
$PY -m pip install -r requirements.txt
$PY verify_data.py --full                          # data integrity
$PY -m unittest discover -s tests -v               # SC-005
bash run.sh --split dev  --output output/dev_v1    # SC-001..004
$PY evaluate.py --split dev --run-dir output/dev_v1
bash run.sh --split dev  --output output/dev_v1b   # SC-003: compare doc_ids with dev_v1
bash scripts/baseline_demo_eval.sh                 # SC-002 lower bound
bash run.sh --split test --output output/test_final  # last step, config frozen
```

Map: each spec Success Criterion SC-00x → the command in the comment above. Record results in
`analysis.md`.
