# Atlas · 模型评测与选型（Atlas Eval）

> 我要回答一个问题：**你的业务场景，到底该用多大的模型？**

> 📄 **在线版报告（GitHub Pages）**：https://chensiyuan-dev.github.io/atlas-eval/

[![cpu-smoke](https://github.com/chensiyuan-dev/atlas-eval/actions/workflows/cpu-smoke.yml/badge.svg)](https://github.com/chensiyuan-dev/atlas-eval/actions/workflows/cpu-smoke.yml)

**零依赖复现**：判分、推荐、报告、画图、失败聚类全部只用 Python 标准库（Python 3.10+），clone 下来不用 `pip install` 就能跑；只有本地跑模型推理才需要 GPU 依赖（见 `requirements-gpu.txt`）。每次 push 自动跑 CPU 冒烟自检，见 Actions。

## 为什么做这个

7B 和 32B 模型的推理成本差好几倍，但准确率到底差多少？
网上说法很多，我打算用自己构建的任务集，实测**准确率、耗时、单次成本**三个指标，
给出"够用且最便宜"的选型结论，所有数据可复现。

## 第一阶段目标（2026 年 12 月）

- [x] 构建 200 条客服问答任务集（200/200 完成，字段设计✔，六类分布 40/40/30/30/30/30✔）
- [x] 用 vLLM 部署 Qwen 7B，批量推理输出 JSONL
- [x] 判分脚本：一条命令输出准确率、耗时、成本（已入库并本地调通）
- [x] W3-④ GPU 全量实测 200 条：准确率 36% / 推理 75.3s / 单次估算 ¥0.34（`outputs/run_20261214_131347/`）
- [x] W4 第一份评测报告：[`docs/report_v1.md`](docs/report_v1.md)（3 张表 + 1 张图）；12 月花费记录：[`docs/cost.md`](docs/cost.md)

## 当前进度

W1 完成：仓库✔ README✔ 字段设计✔ 样例 50 条入库✔
W2 完成：4090D 按量租卡✔ vLLM 0.11.0 + Qwen2.5-7B-Instruct✔ 50 条批量推理 JSONL✔（生成 6.8s）3 条踩坑笔记✔；单次租卡成本约 ¥1.75，用完即关机
W3 完成：200 条任务集✔（`data/qa_v1.jsonl`）；判分脚本✔（`score.py` 规则+DeepSeek裁判、`run_eval.py` 一条命令出三指标）；GPU 全量实测✔（200/200 判分零失败，总准确率 0.36：keyword 0.9286 / llm 0.2089；推理 75.27s；详见 `outputs/run_20261214_131347/report.md`）
W4 完成：第一份评测报告✔（`docs/report_v1.md`，3 张表 + 1 张图）；成本记录✔（12 月累计约 ¥3.2 / 预算 ¥30）
2027-01 W1 完成（提前）：报告转静态网页 `docs/index.html`✔（GitHub Pages，首屏 问题—做法—结论，移动端适配）→ https://chensiyuan-dev.github.io/atlas-eval/
test-readme 分支练习：这条改动会通过 PR 合并。
2027-01 W2 完成（提前）：图 2 成本/耗时拆解✔（`docs/assets/report_v1_cost_latency.svg`，读 `metrics.json` 可复算）；失败样例 6 条✔（初版已放入）；版本号 `v0.1.0` 与随机种子 `seed=42` 固定✔
2027-01 W3/W4 顺延至寒假（已设 2027-01-15 10:00 提醒）：W3 录 90 秒演示视频、W4 发帖收集反馈。
2027-02 W1 完成（提前）：第 2 套任务集「商品文案 v1」100 条✔（`data/copywriting_v1.jsonl`，10 类×10 / 5 体裁×20，`rule+manual` 判分）；判分规则文档 `docs/copywriting_scoring.md`✔；规则判分器 `scripts/score_copywriting.py`（格式校验与判分冒烟通过）。
2027-02 W2 完成（提前）：第 3 套任务集「代码修复 v1」100 条✔（`data/codefix_v1.jsonl`，25 类×4，每条带可执行测试；坏代码必挂、参考修复必过已逐条验证）；设计文档 `docs/codefix_scoring.md`✔；测试判分器 `scripts/score_codefix.py`。
2027-02 W3 完成（提前）：接入 5 个模型（Qwen2.5-0.5B/1.5B-AWQ/3B-AWQ/7B-AWQ 本地 vLLM 0.11.0 + DeepSeek-V3 API），统一推理入口 `scripts/run_matrix.py`（一条 `--model` 切换）；单卡 RTX 6000D 记录显存（10.9/10.9/13.5/17.9 GB）与加载耗时；完成 3 套任务集 × 5 模型 = 2000 次推理（400 条/模型）。
2027-02 W4 完成（提前）：推荐逻辑 v0（`scripts/recommend.py` + `configs/recommendation_v0.json` → `outputs/matrix/run_20261217/recommendation.json`）；第二份报告 `docs/report_v2.md`（5 模型总览、显存、3 场景推荐、敏感性分析、QA 六类弱项、局限）。结论：按 50%/65%/70% 先验质量门槛，3 个场景唯一过线的都是 DeepSeek-V3 API（QA 74.0% / 文案 92.0% / 代码 92.0%）；本地最高为 7B AWQ（37.0% / 43.0% / 68.0%），单项成本约为 API 的 1/35、1/12、1/8，但质量未过线。本轮是 400×5=2000 次推理，与原计划 3000 次的口径差异已在报告局限中如实写明。
2027-02 W4 网页同步（提前）：GitHub Pages 首页 `docs/index.html` 升级为报告 v2（首屏结论 + 5 模型对比 + 显存 + 三场景推荐 + 敏感性 + QA 六类弱项 + 复现），v1 原始网页存档在 `docs/report_v1.html`，两页互相可跳转。
2027-03 W2 完成（提前）：OSPP 选题调研 `docs/ospp_research.md`✔（官网当前可查看的 104 个项目中选 3 个：KubeEdge-Ianvs 云边 AI Infra 故障修复智能体基准、vLLM Semantic Router 全栈智能推理路由、讯飞 SkillHub Agent Skill 自动化评测平台；含仓库代码阅读与各约 200 字理解；2027 项目列表发布后需复核编号与课题）。
2027-03 W3 初稿完成（提前）：OSPP 申请书初稿 `docs/ospp_application_ianvs.md`✔（按首选 KubeEdge-Ianvs 2698a0025 起草：操作步骤 + 导师邮件模板 + 个人陈述 + 技术方案 + 4 个月时间表 + 风险与检查清单；2027 项目发布后需复核并请老师/学长审阅 ≥1 条意见）。
2027-03 W4 CLI 完成（提前）：新增统一 CLI `scripts/atlas_cli.py`✔（`single` 单任务集 / `matrix` 多模型矩阵 / `report` 由已有汇总重出报告；一条命令串起推理→判分→推荐→报告，并生成 `cli_manifest.json` 记录版本、seed、每步命令及输入/输出 sha256；本地已离线冒烟验证）。W4 的 OSPP 提交待 2027 官方开放，剪作品顺延寒假。
2027-03 W1 顺延至寒假：确认是否已进组；未进组则联系 2 位老师（附仓库链接），已进组则接第一个小任务并确认组会/对接人。
2027-05 W2 评测台 v1.0 交互功能完成（提前）：`docs/index.html` 新增“交互推荐”区——选场景、拖质量阈值、填单条预算/耗时上限、选 cheapest/highest_quality，实时给出推荐模型与理由；无模型过线时输出 `no_feasible_model` 不硬推；新增“不可验证需求”提示与需求检查（多轮对话、长视频/图片等未覆盖需求明确拒绝推荐）。已用 Edge CDP 验证默认推荐、预算收紧无解、文案场景放宽到 40% 选 7B AWQ、不可验证需求拦截、390px 手机端无横向溢出。剩余验收：找 3 人试用收集反馈。
2026-12-18 朋友试用反馈修复：去掉公开页面上的内部 W 周次术语，改为直白章节名与“数据采集 2026-12-17 / 页面更新 2026-12-18”；需求检查改为保守关键词初筛（统一大小写，明确排除 RAG/知识库/聊天机器人/游戏/写代码，绿色匹配改为蓝色“仅初筛”提示，认不出则提示无法判断）；单一合格模型时明确写“唯一过线、不是成本最低”，并补本地最强 7B 的差距/成本对比与耗时口径提醒。
2026-12-18 第二轮 10 条反馈修复：需求初筛移除“写个/写段/做一个/实现一个”等通用动词，英文关键词按词边界匹配（`both` 不再命中 `bot`），带否定的“不需要多轮对话”不再误伤，代码修复只认修复/报错线索；单一合格分支读取当前策略（highest_quality 不再写成 cheapest），只和“确实更便宜且未过线”的候选比较，没有更便宜替代品时不再劝换；预算/耗时为空或负数时阻止推荐并标红 `aria-invalid`；成本按显示精度 5 位小数比较、`step=0.00001`，输入页面显示的 ¥0.00306 可通过；点击按钮有状态播报与结果高亮；主页面与 v1 存档的灰色文字加深到对比度 5.49:1、正文链接加下划线、所有横向滚动表格/候选表/代码块可键盘聚焦并带 aria-label。
2027-04 W3 README FAQ 完成（提前）：README 新增「FAQ / 常见报错」5 条，全部收录真实报错原文（pip 下载超时、AutoDL 学术加速下线、transformers 5.x 兼容、Git SSL 证书、本地无 vLLM 环境）；后续陌生人复现的新报错按原文继续追加。
2027-07 W4 失败聚类完成（提前，第二版）：`scripts/cluster_failures.py` + `docs/failure_modes.md` 基于 `outputs/matrix/run_20261217` 已有 2000 条判分结果（不重新推理、不调用 API）；把评分检查项与失败归因分层，QA 改为 5 个可重叠维度（去掉 M3 兜底桶、主观项标注“裁判称/裁判认为”并做一致性抽查），代码修复按原题 category 合并为 6 个失败组，文案拆出超长/过短与重叠统计；42 道不同原题例子、每类 3 条，脚本内置覆盖校验且重复运行哈希一致。
2027-05 W4 作品集入口页初稿完成（提前）：新增 `docs/portfolio.html`，一页三个入口（GitHub 仓库 / 评测报告与交互推荐 / 90 秒演示视频占位），含项目关键数字、三个入口卡片、项目说明和三场景推荐结论；视频入口读取页面脚本里的 `VIDEO_URL`，录制后填入链接自动启用；已用桌面截图检查版式。

## 仓库结构

- `data/qa_v0.jsonl` — 50 条客服问答任务集（六字段，设计见 `docs/taskset_design.md`）
- `data/qa_v1.jsonl` — 200 条完整任务集（v0 + 三批扩充，W3-1；42 条 keyword 判分 + 158 条 llm 判分）
- `data/copywriting_v1.jsonl` — 第 2 套任务集：100 条商品文案（10 类×10、5 体裁×20；字段与规则见 `docs/copywriting_scoring.md`）
- `data/codefix_v1.jsonl` — 第 3 套任务集：100 条 Python 代码修复（25 类×4，每条带可执行测试；见 `docs/codefix_scoring.md`）
- `scripts/score_copywriting.py` — 商品文案规则判分器 + 任务集校验 + 人工抽检抽样
- `scripts/score_codefix.py` — 代码修复测试判分器（子进程跑断言；支持任务集校验）
- `docs/copywriting_scoring.md` — 商品文案任务集字段、规则判分与人工抽检办法
- `docs/codefix_scoring.md` — 代码修复任务集字段与测试判分规则
- `scripts/run_batch.py` — vLLM 离线批量推理脚本（W2，v0 复现用）
- `scripts/score.py` — 判分器：keyword 规则 + LLM 裁判兜底（纯标准库，带缓存）
- `scripts/run_eval.py` — 一条命令评测：推理 → 判分 → 三指标报告
- `outputs/qwen7b_answers_v0.jsonl` — 50 条推理结果（原六字段 + output）
- `outputs/run_20261214_131347/` — W3-④ 全量实测产物（scores / score_summary / metrics / report 入库；answers.jsonl 原始输出与 eval.log 完整日志因体积存本地项目目录）
- `docs/taskset_design.md` — 字段与判分方式设计
- `docs/scoring.md` — 判分与三指标口径、用法、本地测试记录
- `docs/report_v2.md` — 2027-02 W4 第二份评测报告（5 模型 × 3 任务集、显存/成本/延迟、推荐逻辑 v0 三场景结论 + 敏感性）
- `docs/ospp_research.md` — 2027-03 W2 OSPP 选题调研（3 个“评测/推理优化”候选课题、仓库代码阅读与各约 200 字理解）
- `docs/ospp_application_ianvs.md` — 2027-03 W3 OSPP 申请书初稿（Ianvs 操作指南 + 导师邮件模板 + 申请书正文）
- `configs/models.json` — 5 模型统一配置（本地 vLLM 路径/量化/显存比例 + DeepSeek API）
- `configs/recommendation_v0.json` — 推荐逻辑 v0 门槛（质量/成本/延迟 + cheapest/highest_quality）
- `scripts/run_matrix.py` — 统一推理入口（`--model` 切换模型；输出 answers/metrics/显存）
- `scripts/score_matrix.py` — 5 模型 × 3 任务集统一判分与 `matrix_summary.json` 汇总
- `scripts/recommend.py` — 预算×质量×延迟推荐逻辑 v0
- `scripts/make_report_v2.py` — 从 `matrix_summary.json` + `recommendation.json` 生成 `docs/report_v2.md`
- `scripts/atlas_cli.py` — 2027-03 W4 统一 CLI（`single` / `matrix` / `report`，一条命令跑完整流程并生成 `cli_manifest.json`）
- `scripts/cluster_failures.py` — 2027-07 W4 失败聚类脚本（读取已有分数/答案生成失败分析文档；纯标准库，不需要 GPU / API；内置覆盖校验与确定性例子选择）
- `docs/failure_modes.md` — 2027-07 W4 Atlas 失败分析（评分检查项触发统计 + QA 5 个可重叠归因维度 + 代码 6 个失败组 + 裁判一致性抽查 + 42 道不同原题例子）
- `docs/portfolio.html` — 2027-05 W4 作品集入口页初稿（仓库 / 报告 / 视频三个入口；视频链接待录制后填 `VIDEO_URL`）
- `outputs/matrix/run_20261217/` — 5 模型完整运行结果（汇总/指标/推荐 + 每个模型的 `*_answers.jsonl` / `*_scores.jsonl` / `*_score_summary.json` / `model_summary.json`；完整 answers / scores 约 2 MB 已入库，可直接复跑失败聚类和推荐报告）
- `docs/report_v1.md` — W4 第一份评测报告（表 1 三指标总览 / 表 2 分类别准确率 / 表 3 成本明细 + 图 1 + 图 2）
- `docs/index.html` — GitHub Pages 首页：评测台 v1.0（交互推荐：选预算 → 推荐模型与理由 + 不可验证需求提示）+ 报告 v2 完整内容（5 模型对比 / 显存 / 推荐 / 敏感性 / QA 六类弱项 / 复现）
- `docs/report_v1.html` — 报告 v1 原始网页存档（可从 v2 页面顶部「v1 存档」进入）
- `docs/assets/report_v1_category_accuracy.svg` — 图 1 分类别准确率柱状图
- `docs/assets/report_v1_cost_latency.svg` — 图 2 单次评测成本与耗时拆解（数据来自 `metrics.json`）
- `docs/cost.md` — 12 月花费记录（预算 ¥30，已花约 ¥3.2）
- `docs/pitfalls.md` — 复现踩坑笔记
- `VERSION` — 项目版本号（当前 `0.1.0`，与 Release `v0.1.0` 对应）
- `scripts/plot_category_accuracy.py` — 从 scores.jsonl 重画图 1（不需要 GPU）
- `scripts/plot_cost_latency.py` — 从 metrics.json 重画图 2 成本/耗时拆解（不需要 GPU）

## 一条命令跑评测（2027-03 W4 CLI，复现）

```bash
# 单任务集完整流程（无 GPU 时可复用已有答案；去掉 --skip-infer 就是 GPU 推理全流程）
python scripts/atlas_cli.py single --taskset data/qa_v1.jsonl --skip-infer \
  --answers outputs/matrix/run_20261217/qwen25-7b-awq/qa_v1_answers.jsonl \
  --judge-backend none --out-dir outputs/cli_single_smoke

# 多模型 × 多任务集完整流程（--skip-infer/--skip-existing 复现已有 run；不传则重跑推理/判分）
python scripts/atlas_cli.py matrix --run-dir outputs/matrix/run_20261217 \
  --skip-infer --skip-existing --judge-backend deepseek --report-out docs/report_v2.md

# 只重算推荐 + 重出报告
python scripts/atlas_cli.py report --run-dir outputs/matrix/run_20261217 --out docs/report_v2.md
```

每一步都会写 `cli_manifest.json`：记录版本、seed、argv、每步命令、输入/输出文件 sha256。

## 跑 5 模型矩阵（2027-02 W3/W4，复现）

```bash
# 每个本地模型单独一次调用（单卡串行，避免显存残留）；--gpu-price 填实时时租价
python scripts/run_matrix.py --config configs/models.json --model qwen25-7b-awq --run-dir outputs/matrix/run_20261217 --gpu-price 6.46
# API 对照模型；其余 4 个本地 key：qwen25-05b / qwen25-15b-awq / qwen25-3b-awq
export DEEPSEEK_API_KEY=sk-xxx
python scripts/run_matrix.py --config configs/models.json --model deepseek-chat --run-dir outputs/matrix/run_20261217

# 判分汇总（本地可跑；会调用 DeepSeek 裁判 158 条 QA × 4 个本地模型；已有 summary 可加 --skip-existing）
python scripts/score_matrix.py --run-dir outputs/matrix/run_20261217 --judge-backend deepseek --workers 4
# 推荐与报告
python scripts/recommend.py --run-dir outputs/matrix/run_20261217
python scripts/make_report_v2.py --run-dir outputs/matrix/run_20261217
```

## 失败聚类（2027-07 W4，复现，不需要 GPU / API）

```bash
python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 --out docs/failure_modes.md
```

读取 `outputs/matrix/run_20261217/<model>/<task>_scores.jsonl` 与 `*_answers.jsonl`，按固定规则生成 `docs/failure_modes.md`：评分检查项触发（文案字数/违禁词/硬性要求、代码断言/运行时异常）与失败归因（QA 5 个可重叠维度、代码 6 个失败组）分层统计；脚本内置条数、无未判分项、失败全覆盖校验，重复运行结果一致。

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

## 首次全量实测（W3-④，2026-12-14）

| 指标 | 数值 |
|---|---|
| 准确率（200/200 已判，零失败） | **0.36**（keyword 0.9286 / llm 0.2089） |
| 推理耗时 | 75.27 s（376.3 ms/条，输出约 572 tok/s） |
| 单次成本估算 | ¥0.3356（GPU 窗口 ¥0.1956 + 裁判 ¥0.13995） |

分类别：账户 0.50 / 商品 0.43 / 优惠 0.40 / 退款 0.40 / 投诉 0.30 / 物流 0.175。
初步结论：7B 在规则可判的简单题上接近可用（93%），但需要安抚情绪、多要点覆盖的复杂客服题（llm 判分）只有 21%——物流类最弱。完整报告与结论见 [docs/report_v1.md](docs/report_v1.md)。

硬件说明：计划租 4090D，实测当日全平台 4090D/4090/3090 均无空闲，改为**克隆 W2 实例至 RTX 6000D 84GB**（西北B区 F73 机，¥6.46/时）。vLLM 0.11.0 + torch 2.8.0+cu128 在该卡（Blackwell sm_120）验证可用，模型加载约 2.5s。开机至关机约 12 分钟，实际账单约 ¥1.3（含克隆与判分时间）；脚本窗口估算 ¥0.34 仅为推理+判分部分。12 月 GPU 累计约 ¥3.1 / 预算 ¥30。

## 复现踩坑

- [W2 踩坑笔记（3 个真实踩坑）](docs/pitfalls.md)

## FAQ / 常见报错

以下 5 条来自真实复现报错原文，不是编的；遇到新报错，请把终端原文整段贴进这里继续追加。

### 1. pip 安装 vLLM 超时：`ReadTimeoutError`

**报错原文：**

```text
ReadTimeoutError: HTTPSConnectionPool(host='mirrors.aliyun.com', port=443): Read timed out.
```

**原因：** 默认 15 秒超时，大 wheel 还没下完就断流。

**解决：** 换清华源并加大超时：

```bash
pip install vllm==0.11.0 transformers==4.57.1 modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60
```

### 2. AutoDL 学术加速停止维护，GitHub/HuggingFace 直连失败

**报错原文：**

```text
由于学术加速存在安全漏洞，即日起AutoDL停止维护学术加速，建议您使用三方资源：
GitHub: https://ghproxy.com/ ；HuggingFace: https://hf-mirror.com/
```

**解决：** 改用实测可用的镜像前缀（以 `qa_v0.jsonl` 为例）：

```bash
curl -o qa_v0.jsonl https://ghfast.top/https://raw.githubusercontent.com/chensiyuan-dev/atlas-eval/main/data/qa_v0.jsonl
wc -l qa_v0.jsonl   # 应为 50
```

### 3. vLLM 0.11.0 与 transformers 5.x 不兼容

**报错原文：**

```text
AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
```

**原因：** vLLM 0.11.0 没锁 transformers 上限，pip 自动装了 5.x；`import vllm` 能过，但 tokenizer 初始化时炸。

**解决：**

```bash
pip install transformers==4.57.1 -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60
pip list | grep transformers   # 确认是 4.x
```

### 4. git 拉仓库报 SSL 证书错误

**报错原文：**

```text
fatal: unable to access 'https://github.com/chensiyuan-dev/atlas-eval.git/': SSL certificate OpenSSL verify result: unable to get local issuer certificate (20)
```

**原因：** 本机 Git 使用的 OpenSSL 找不到可信 CA 证书链。

**解决：** 长期做法是更新 Git / 系统根证书；在确认网络可信时，本机实测可临时这样拉：

```bash
git -c http.sslVerify=false clone https://github.com/chensiyuan-dev/atlas-eval.git
```

### 5. 本地没有 GPU / 没装 vLLM 时直接 `import vllm`

**报错原文：**

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import vllm
ModuleNotFoundError: No module named 'vllm'
```

**解决：** 本地没有 GPU 时不要跑 vLLM 推理；直接复用仓库里已有结果跑推荐和报告：

```bash
python scripts/recommend.py --run-dir outputs/matrix/run_20261217
python scripts/make_report_v2.py --run-dir outputs/matrix/run_20261217
```

GPU 推理需要到已装 vLLM 的 Linux GPU 环境（如 AutoDL）运行。
