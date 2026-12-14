# Atlas · 模型评测与选型

> 我要回答一个问题：**你的业务场景，到底该用多大的模型？**

## 为什么做这个

7B 和 32B 模型的推理成本差好几倍，但准确率到底差多少？
网上说法很多，我打算用自己构建的任务集，实测**准确率、耗时、单次成本**三个指标，
给出"够用且最便宜"的选型结论，所有数据可复现。

## 第一阶段目标（2026 年 12 月）

- [x] 构建 200 条客服问答任务集（200/200 完成，字段设计✔，六类分布 40/40/30/30/30/30✔）
- [x] 用 vLLM 部署 Qwen 7B，批量推理输出 JSONL
- [x] 判分脚本：一条命令输出准确率、耗时、成本（已入库并本地调通，GPU 全量实测见 W3-④）
- [ ] 产出第一份评测报告

## 当前进度

W1 完成：仓库✔ README✔ 字段设计✔ 样例 50 条入库✔
W2 完成：4090D 按量租卡✔ vLLM 0.11.0 + Qwen2.5-7B-Instruct✔ 50 条批量推理 JSONL✔（生成 6.8s）3 条踩坑笔记✔；单次租卡成本约 ¥1.75，用完即关机
W3 进行中：200 条任务集✔（`data/qa_v1.jsonl`）；判分脚本✔（`score.py` 规则+DeepSeek裁判、`run_eval.py` 一条命令出三指标，本地调通：keyword 12/12、裁判冒烟 3 条、缓存防重复扣费验证✔）；租卡全量实测待做

## 仓库结构

- `data/qa_v0.jsonl` — 50 条客服问答任务集（六字段，设计见 `docs/taskset_design.md`）
- `data/qa_v1.jsonl` — 200 条完整任务集（v0 + 三批扩充，W3-1；42 条 keyword 判分 + 158 条 llm 判分）
- `scripts/run_batch.py` — vLLM 离线批量推理脚本（W2，v0 复现用）
- `scripts/score.py` — 判分器：keyword 规则 + LLM 裁判兜底（纯标准库，带缓存）
- `scripts/run_eval.py` — 一条命令评测：推理 → 判分 → 三指标报告
- `outputs/qwen7b_answers_v0.jsonl` — 50 条推理结果（原六字段 + output）
- `docs/taskset_design.md` — 字段与判分方式设计
- `docs/scoring.md` — 判分与三指标口径、用法、本地测试记录
- `docs/pitfalls.md` — 复现踩坑笔记

## 复现步骤（v0，AutoDL）

1. 按量租 4090/4090D，镜像选 PyTorch 2.8.0 / Python 3.12(ubuntu22.04) / CUDA 12.8
2. 装环境：`pip install vllm==0.11.0 transformers==4.57.1 modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60`；用 modelscope 把 Qwen/Qwen2.5-7B-Instruct 下载到 `/root/autodl-tmp/`
3. 把 `data/qa_v0.jsonl` 放到 `/root/autodl-tmp/qa_v0.jsonl`，运行 `python scripts/run_batch.py`，得到输出 JSONL（路径见脚本头部注释）

路上会踩的坑都记在 [docs/pitfalls.md](docs/pitfalls.md)，先读再跑能省一小时。

## 一条命令评测（W3，AutoDL GPU 机器，仓库根目录）

```bash
export DEEPSEEK_API_KEY=sk-xxx   # 裁判模型用，llm 题判分
python scripts/run_eval.py --taskset data/qa_v1.jsonl --gpu-price <AutoDL页面实时时租价>
```

产出 `outputs/run_<时间戳>/`：answers / scores / metrics.json / report.md（准确率、耗时、成本三指标）。
本地无 GPU 调逻辑：`--skip-infer --answers <已有结果> --judge-backend none`，详见 [docs/scoring.md](docs/scoring.md)。

## 复现踩坑

- [W2 踩坑笔记（3 个真实踩坑）](docs/pitfalls.md)
