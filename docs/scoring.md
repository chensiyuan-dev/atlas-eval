# 判分与三指标设计（W3）

## 两个脚本的分工

| 脚本 | 干什么 | 在哪跑 |
|---|---|---|
| `scripts/score.py` | 判分器：keyword 规则 + LLM 裁判兜底 | 任何机器（纯标准库，无需 pip） |
| `scripts/run_eval.py` | 一条命令：推理 → 判分 → 三指标报告 | GPU 机器（AutoDL）；本地可 `--skip-infer` 调逻辑 |

## 判分规则

- **keyword 题（42/200）**：模型回答包含 `keywords` 全部词 → 1，否则 0。便宜、确定、可复现。
- **llm 题（158/200）**：把「问题 + 期望要点 + 模型回答」交给裁判模型（默认 `deepseek-chat`，temperature=0），
  覆盖全部核心要点判 1，遗漏/答非所问判 0，只输出 `{"score":0|1,"reason":"…"}`。
  期望要点是"要点"不是逐字答案，措辞不同不扣分。
- 裁判提示词版本化（`PROMPT_VERSION=v1`），改提示词必须升版本，否则缓存会串。

## 省钱与可复现设计

1. **先免费调逻辑**：`--judge-backend none` 把 llm 题挂起（pending），keyword 题照常判，不花一分钱。
2. **裁判缓存**：`sha1(提示词版本+裁判模型+id+期望+回答)` 做键，重跑同一份结果不重复扣费（实测二次运行 0 token）。
3. **并发+重试**：默认 4 并发，网络/限流错误指数退避重试 3 次；失败条目标 error 不装死。
4. **固定采样与版本**：推理 temperature=0、max_tokens=512、`seed=42`（`run_eval.py --seed` 可覆盖），与 W2 一致；项目版本号写在仓库根目录 `VERSION`（当前 `0.1.0`），`run_eval.py` 会把 `version` 与 `sampling.seed` 写进 `metrics.json`；任务集 sha256 写进 metrics，保证可复现。

## 三指标口径

- **准确率**：已判条目中 score=1 的比例；keyword / llm / 分类别分开报。pending 不计入分母并显式标注。
- **耗时**：`llm.chat` 批量推理 wall time（秒），换算 ms/条、条/秒。离线批处理测的是吞吐，不是单条在线延迟。
- **成本**：
  - GPU = 时租价(元/时) × 脚本运行窗口(秒)/3600。**注意**：实际计费从开机起算（含装环境/下模型），以 AutoDL 账单为准；
  - 裁判 API = token 用量 × 牌价（默认 deepseek-chat 输入 2 元/百万、输出 8 元/百万，可 `--judge-price-*` 覆盖），估算值；
  - 单条成本 = 总估算 / 条数。

## 用法

```bash
# GPU 机器上一条命令（仓库根目录）：
export DEEPSEEK_API_KEY=sk-xxx        # Windows 用 $env:DEEPSEEK_API_KEY="sk-xxx"
python scripts/run_eval.py --taskset data/qa_v1.jsonl --gpu-price 1.98

# 本地免费调逻辑（复用已有推理结果）：
python scripts/run_eval.py --skip-infer --answers outputs/qwen7b_answers_v0.jsonl \
    --taskset data/qa_v0.jsonl --gpu-price 1.98 --infer-seconds 6.8 --judge-backend none

# 只判分不推理：
python scripts/score.py --answers outputs/qwen7b_answers_v0.jsonl --judge-backend deepseek --ids 1,7,20
```

产物目录 `outputs/run_<时间戳>/`：answers.jsonl、scores.jsonl、score_summary.json、judge_cache.json、metrics.json、report.md。

## 本地测试记录（2026-12-14）

- keyword 规则：v0 50 条中 12 条 keyword 全判对（12/12），38 条 llm 正确挂起。
- LLM 裁判冒烟：id 1/7/20 三条，判 0/1/0，理由与期望要点逐条对应；花费 ¥0.002536（984 入 / 71 出 token）。
- 缓存：同 3 条二次运行命中缓存，0 token ¥0。
- 一条命令流水线（skip-infer）：report.md / metrics.json 正常产出。
- ~~待办：租 4090 对 qa_v1.jsonl 全量 200 条实测（W3-④），出第一份正式报告（W4）。~~
  已完成（2026-12-14 实测，2026-12-17 出报告），见 `outputs/run_20261214_131347/` 与 `docs/report_v1.md`。

## 三个容易误读的点（详见 metrics_notes.md）

1. **keyword 与 llm 是两批不相交的题**（42 / 158），两个准确率不能互相比较；合并值才是 0.36。
2. **成本分两种**：推理成本（GPU 时租）才是选型单价；裁判 API 是评测开销，不摊进模型单价。
3. **样本量有限**：总准确率 95% 区间约 29.7%–42.9%，单类别半宽可达 ±15 个百分点。

完整推导、逐类别区间与"结论能说到什么程度"，见 [metrics_notes.md](metrics_notes.md)。
