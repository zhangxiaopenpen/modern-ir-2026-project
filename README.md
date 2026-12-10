# IR 2026 大作业：BrowseComp-Plus 课程子集上的检索（BM25 基础实现）

本仓库按 **Spec Kit 规范驱动开发** 组织：`constitution → specify → plan → tasks → implement → analyze`，
所有规范、计划、任务和验收证据都在仓库里，便于逐项验收。

| 想看什么 | 在哪里 |
|---|---|
| 项目宪章（硬约束：不读标签、预算、失败不丢题……） | [`.specify/memory/constitution.md`](.specify/memory/constitution.md) |
| 需求规范（用户故事、FR、成功标准 SC） | [`specs/001-baseline-retrieval/spec.md`](specs/001-baseline-retrieval/spec.md) |
| 技术方案与决策依据 | [`plan.md`](specs/001-baseline-retrieval/plan.md)、[`research.md`](specs/001-baseline-retrieval/research.md) |
| 任务清单（勾选即完成） | [`tasks.md`](specs/001-baseline-retrieval/tasks.md) |
| **验收证据**（FR/SC 逐条对应命令与结果） | [`analysis.md`](specs/001-baseline-retrieval/analysis.md) |
| 课程原始说明 / 评测规范 | [`COURSE_README.md`](COURSE_README.md)、[`SPEC.md`](SPEC.md) |

## 组员与分工（占位，提交前填写）

| 姓名 | 学号 | 分工 |
|---|---|---|
| 【待填】 | 【待填】 | 【待填】 |
| 【待填】 | 【待填】 | 【待填】 |

## 方法概述

固定检索流水线，**不调用任何模型、不训练、不联网、不读标签**，完全确定性：

1. **分词**：Unicode 字母数字串 → 小写 → 内置英文停用词 → Snowball 英文词干（PyStemmer）。
2. **索引**（查询前离线构建，约 11 秒、约 140 MB）：两个字段，`head` = URL + 文档开头 4000 字符，`body` = 全文；
   每个字段一个倒排表（CSR，`.npy` 内存映射，因为课程运行器每题新开进程）。
3. **打分**：两字段 BM25 线性组合 `score = w_body·BM25_body + w_head·BM25_head`；并列时按 `doc_id` 字典序，保证确定性。
4. **证据**：对前 5 篇文档各取一个与查询词最匹配的句子窗口（≤500 字符），按原文偏移截取，保证是**逐字连续子串**。
5. **输出**：前 10 篇文档 + 引用；没有阅读模型，所以 `answer=""`、`status=no_answer`（如实，不编造答案）。

参数（`configs/baseline.json`）只在 **train** 的 100 题上调参（`scripts/tune_bm25.py`，4800 组，脚本拒绝 dev/test），
冻结后才在 dev 上报告、最后在 test 上运行一次。调参报告：`docs/tuning_train.json`。

## 环境与安装

需要 Python ≥ 3.10（实验环境 3.11.18）。课程原始工具只用标准库；本方法额外需要：

```bash
conda create -p ./.venv python=3.11 -y   # 或任意 venv
pip install -r requirements.txt           # numpy==2.4.6 scipy==1.17.1 PyStemmer==3.2.1
```

数据：把课程包 `IR_2026_Project.rar` 的内容解压到仓库根目录，得到 `corpus/`、`datas/`（含 `*_labels.jsonl`）。
这些文件**不入库**（`.gitignore`，课程要求不重复打包语料与标签）。

## 运行

```bash
export PYTHON=/path/to/python            # 默认 python3；需已安装 requirements.txt
bash run.sh --split dev  --output output/dev_v1      # 验证集：检查 + 评测 + 报告数据
bash run.sh --split test --output output/test_final  # 测试集：检查（无本地标签，不评测）
```

`run.sh` 依次执行：`verify_data.py --full` → 建索引（已存在则复用） → `run.py` → `scripts/finalize_run.py`
（写入配置哈希、版本、索引开销到 `run_info.json`） → `check_results.py --submission` → （非 test）`evaluate.py` 与
`scripts/make_report_data.py`。任一步失败即非零退出；输出目录非空时拒绝运行。

| 输入 | 输出 |
|---|---|
| `datas/{split}.jsonl`、`corpus/`、`configs/baseline.json` | `OUT/results.jsonl`、`OUT/run_info.json`、`OUT/traces/<id>.jsonl`、`OUT_logs/*.log` |
| （仅 train/dev） | `OUT/metrics.json`、`OUT/per_query.csv`、`OUT/report/{metrics.json,per_query.csv,cost.json,failure_taxonomy.json,cases.md}` |

测试（含课程自带测试；真实数据相关用例在缺少语料时自动跳过）：

```bash
python -m unittest discover -s tests -v
```

## 预算、超时与错误处理

- 预算沿用 `configs/default.json`（600 s/题、≤10 文档、≤5 引用、20–1200 字符），**未放宽**（有测试断言）。
- 每题在独立进程中运行（课程 `run.py`）：崩溃 → `status=error`；超时 → `status=timeout`（保留已完成的 trace）；
  都留在评测分母中，不会丢题（`tests/test_failure_paths.py`）。
- 索引缺失时报错而不是在查询内临时构建（会吞掉每题预算）。
- 方法确定性：重复运行 `doc_ids`、引用完全一致（含不同 `PYTHONHASHSEED`，见 `tests/test_determinism.py`）。

## 随机性

无采样、无模型调用，不存在随机性；调参网格与选择规则固定在 `scripts/tune_bm25.py`。

## 开源代码来源与本组修改

**来源**：`IR_2026_Project`（课程提供）：`run.py`、`check_results.py`、`evaluate.py`、`ir2026.py`、`verify_data.py`、
`run_demo*.sh/py`、`examples/`、`tools/`、`SPEC.md`、`configs/default.json`、`tests/test_pipeline.py`、
`tests/test_method_protocol.py` 为课程原文件，未改动（`README.md` 重命名为 `COURSE_README.md`）。
数据来自 BrowseComp-Plus 的课程子集，许可见 `DATA_USE.md` 与 `licenses/`。依赖：NumPy、SciPy、PyStemmer（Snowball）。
项目脚手架：GitHub Spec Kit（`.specify/`、`.claude/skills/`）。

**本组新增/修改**：`ir_baseline/`、`agent/solution.py`（实现课程模板）、`configs/baseline.json`、`scripts/`、`run.sh`、
`tests/test_{tokenize,bm25,evidence,determinism,failure_paths,no_label_access,pipeline_integration}.py`、`requirements.txt`、
`specs/`、`docs/tuning_train.json`。

## 提交前自查

- [ ] 组员信息已填（本页与报告首页）
- [ ] `git status` 中没有 `corpus/`、标签、`output/`、`index_cache/`、API 密钥
- [ ] `bash run.sh --split test` 通过 `check_results.py --submission`
- [ ] 按课程要求打包为 `IR大作业_组长姓名.zip`（源码、依赖说明、配置、`run.sh`、test 的 `results.jsonl`/`run_info.json`/`traces/`、实验报告）
