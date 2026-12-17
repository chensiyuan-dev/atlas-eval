# 报告 v2：5 个模型 × 3 套任务集的「质量—成本—延迟」选型基线

> 生成时间：2026-12-17 17:33:55 ｜ 数据：`outputs/matrix/run_20261217/matrix_summary.json`

## 一、这轮要回答什么

W3 接入 5 个模型跑同一套任务集，W4 把「质量—成本—延迟」变成可执行的推荐逻辑 v0。核心问题：**同一个客服/文案/代码修复任务，哪个模型够用且最便宜？**

- 5 个模型：Qwen2.5-0.5B-Instruct、Qwen2.5-1.5B-Instruct-AWQ、Qwen2.5-3B-Instruct-AWQ、Qwen2.5-7B-Instruct-AWQ（本地 vLLM 0.11.0）与 DeepSeek-V3 API（`deepseek-chat`）
- 3 套任务集：客服问答 `qa_v1` 200 条、商品文案 `copywriting_v1` 100 条、代码修复 `codefix_v1` 100 条
- 规模：400 条/模型 × 5 模型 = **2000 次推理**；同一个任务集所有模型使用同一输入与同一套判分
- 推理口径：temperature=0、seed=42；max_tokens 分别为 512 / 256 / 512；本地模型单卡 RTX 6000D 84GB（vLLM 批量离线推理），API 模型并发 4
- 显存记录：vLLM 下记录 `nvidia-smi` 整卡占用；vLLM V1 在独立 EngineCore 子进程执行，主进程 PyTorch 峰值取不到（详见第三节）。vLLM 会按 `gpu_memory_utilization` 预分配 KV cache，因此表中是**预留占用**，不是理论最低显存

## 二、总览：质量、速度、成本

| 模型 | QA 总体 | QA 规则子集(42) | QA 裁判子集(158) | 商品文案(100) | 代码修复(100) | 加权准确率(400) | 推理总耗时 | 单条推理成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct (bf16) | 14.5% | 59.5% | 2.5% | 5.0% | 33.0% | 16.8% | 107.8 s | ¥0.00048 |
| Qwen2.5-1.5B-Instruct-AWQ (int4) | 15.0% | 59.5% | 3.2% | 2.0% | 34.0% | 16.5% | 84.7 s | ¥0.00038 |
| Qwen2.5-3B-Instruct-AWQ (int4) | 26.5% | 85.7% | 10.8% | 25.0% | 60.0% | 34.5% | 14.7 s | ¥0.00007 |
| Qwen2.5-7B-Instruct-AWQ (int4) | 37.0% | 95.2% | 21.5% | 43.0% | 68.0% | 46.2% | 16.6 s | ¥0.00007 |
| DeepSeek-V3 (API: deepseek-chat) | 74.0% | 97.6% | 67.7% | 92.0% | 92.0% | 83.0% | 212.1 s | ¥0.00184 |

> 单条推理成本：本地模型按「GPU 时租价 × 任务推理秒数 ÷ 条数」估算，API 模型按 token 牌价估算；不含模型下载、装环境、人工与判分（QA 裁判成本见下）。

## 三、W3 验收：显存占用与加载耗时

| 模型 | 加载耗时 | vLLM 预留显存（nvidia-smi） | PyTorch 峰值 allocated | 量化 |
|---|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct (bf16) | 16.3 s | 10889 / 85651 MB | - | bf16 |
| Qwen2.5-1.5B-Instruct-AWQ (int4) | 31.4 s | 10885 / 85651 MB | - | AWQ-int4 |
| Qwen2.5-3B-Instruct-AWQ (int4) | 8.8 s | 13481 / 85651 MB | - | AWQ-int4 |
| Qwen2.5-7B-Instruct-AWQ (int4) | 24.5 s | 17915 / 85651 MB | - | AWQ-int4 |
| DeepSeek-V3 (API: deepseek-chat) | - | -（云端 API） | - | API |

口径：表中显存为 `gpu_memory_utilization` 配置下的 vLLM 预留显存（0.5B/1.5B：0.12；3B：0.15；7B：0.20），仅作横向记录，不代表最小可运行显存。vLLM V1 在独立的 EngineCore 子进程中执行模型，主进程的 `torch.cuda.max_memory_allocated()` 取不到子进程峰值（记录为 0），因此表中 PyTorch 峰值标为“-”，以 `nvidia-smi` 的整卡占用为准。

## 四、W4 验收：推荐逻辑 v0 的三个场景结论

推荐规则：先过「质量阈值 / 单条成本上限 / 平均耗时上限」硬门槛，再在合格模型里按 `cheapest`（够用且最便宜）或 `highest_quality`（质量优先）选择；无模型达标时明确标记，不硬推。

| 场景 | 任务集 | 门槛（质量 / 单条成本 / 耗时） | 状态 | 推荐模型 | 质量 | 单条成本 | 平均耗时 |
|---|---|---|---|---|---:|---:|---:|
| 客服 FAQ 自动回复（预算优先） | qa_v1 | ≥50.0% / ≤¥0.0050 / ≤5000 ms | `ok` | **DeepSeek-V3 (API: deepseek-chat)** | 74.0% | ¥0.00306 | 3441 ms |
| 商品文案批量生产（均衡） | copywriting_v1 | ≥65.0% / ≤¥0.0100 / ≤3000 ms | `ok` | **DeepSeek-V3 (API: deepseek-chat)** | 92.0% | ¥0.00082 | 888 ms |
| 研发代码修复助手（质量优先） | codefix_v1 | ≥70.0% / ≤¥0.0200 / ≤5000 ms | `ok` | **DeepSeek-V3 (API: deepseek-chat)** | 92.0% | ¥0.00040 | 637 ms |

- **客服 FAQ 自动回复（预算优先）**：选 **DeepSeek-V3 (API: deepseek-chat)**（质量 74.0%，单条 ¥0.00306，平均 3441 ms）。仅 1 个模型通过质量≥50%、单条成本≤0.005、平均耗时≤5000ms 门槛，按 cheapest 策略直接选中。
- **商品文案批量生产（均衡）**：选 **DeepSeek-V3 (API: deepseek-chat)**（质量 92.0%，单条 ¥0.00082，平均 888 ms）。仅 1 个模型通过质量≥65%、单条成本≤0.01、平均耗时≤3000ms 门槛，按 cheapest 策略直接选中。
- **研发代码修复助手（质量优先）**：选 **DeepSeek-V3 (API: deepseek-chat)**（质量 92.0%，单条 ¥0.00040，平均 637 ms）。仅 1 个模型通过质量≥70%、单条成本≤0.02、平均耗时≤5000ms 门槛，按 highest_quality 策略直接选中。

> 阈值是业务可调参数，先验设定、不是从结果反推；真实结果不达标时推荐逻辑会明确输出 `below_quality_threshold` / `no_feasible_model`，避免把不够用的模型硬推上线。

## 五、敏感性：质量门槛一变，结论怎么变

官方推荐用 `configs/recommendation_v0.json` 的先验门槛；下面只做敏感性演示，回答「如果业务愿意放宽质量底线，会不会选更便宜的本地模型」。

- **FAQ 质量线降到 35%（人工复核兜底），成本≤¥0.005、耗时≤5000ms，按 cheapest**：达标模型 Qwen2.5-7B-Instruct-AWQ (int4)、DeepSeek-V3 (API: deepseek-chat)；选出 **Qwen2.5-7B-Instruct-AWQ (int4)**（质量 37.0%、单条 ¥0.00009、平均 49 ms）。
- **商品文案质量线降到 40%，成本≤¥0.01、耗时≤3000ms，按 cheapest**：达标模型 Qwen2.5-7B-Instruct-AWQ (int4)、DeepSeek-V3 (API: deepseek-chat)；选出 **Qwen2.5-7B-Instruct-AWQ (int4)**（质量 43.0%、单条 ¥0.00007、平均 40 ms）。
- **代码修复质量线降到 65%，成本≤¥0.02、耗时≤5000ms，按 highest_quality**：达标模型 DeepSeek-V3 (API: deepseek-chat)、Qwen2.5-7B-Instruct-AWQ (int4)；选出 **DeepSeek-V3 (API: deepseek-chat)**（质量 92.0%、单条 ¥0.00040、平均 637 ms）。

> 敏感性说明：质量门槛是业务容忍度，不是模型能力本身。50%/65%/70% 的先验门槛下本地 7B AWQ 全不过线；把 FAQ 质量线放宽到 35% 或文案放宽到 40% 时，7B AWQ 就会成为「够用且最便宜」的选择。

## 六、QA 六类题表现（找弱项）

| 模型 | 物流查询 | 退款售后 | 账户问题 | 商品咨询 | 投诉情绪 | 优惠活动 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct (bf16) | 10.0% | 15.0% | 20.0% | 16.7% | 10.0% | 16.7% |
| Qwen2.5-1.5B-Instruct-AWQ (int4) | 17.5% | 10.0% | 26.7% | 13.3% | 3.3% | 20.0% |
| Qwen2.5-3B-Instruct-AWQ (int4) | 17.5% | 25.0% | 40.0% | 26.7% | 13.3% | 40.0% |
| Qwen2.5-7B-Instruct-AWQ (int4) | 25.0% | 40.0% | 56.7% | 43.3% | 20.0% | 40.0% |
| DeepSeek-V3 (API: deepseek-chat) | 72.5% | 82.5% | 83.3% | 80.0% | 40.0% | 83.3% |

## 七、结论与边界

- **三场景推荐**：按当前先验门槛，三个场景唯一过线的都是 DeepSeek-V3 API（FAQ 74.0%、文案 92.0%、代码 92.0%）；本地四档 Qwen2.5 全部未达到质量线，所以本轮还不能得出“本地 7B 可替代 API”的选型结论，本地最接近的是 7B AWQ（37.0%/43.0%/68.0%）。
- **本地梯队**：7B AWQ 在三项均为本地最高（QA 37.0%、文案 43.0%、代码 68.0%），3B AWQ 次之（26.5% / 25.0% / 60.0%），0.5B/1.5B 在 QA 与文案上基本不可用（QA 14.5% / 15.0%，文案 5.0% / 2.0%）。
- **成本视角**：7B AWQ 单条推理估算成本为 QA ¥0.00009、文案 ¥0.00007、代码 ¥0.00005，约为 DeepSeek API 的 1/35、1/12、1/8；但质量不过线时这个差价买不到可上线的效果。若业务愿意以人工复核兜底并接受更低质量底线，7B AWQ 是 FAQ/文案预算优先的备选（见第五节敏感性分析）。
- 本报告只是一次 5 模型 × 3 任务集基线：不是全面选型结论；没有覆盖多轮对话、长上下文、RAG、函数调用、线上 P95 延迟、A/B 人工评测。
- 口径与局限：本地模型平均耗时是离线 vLLM 批处理按条摊薄（不是在线延迟）；API 平均耗时是并发 4 下的端到端均值；均非线上 P95。单次运行、单一 seed=42、单次 LLM 裁判（只判 158 条 QA）；任务集、提示词与阈值均自建；显存为 vLLM 预留值而非最小可运行显存；成本不含模型下载、环境安装、人工与判分。
- 与原计划的差异：原计划 5 模型含 14B-AWQ 与 InternLM2.5-7B、计划写 3000 次推理；本次因 AutoDL 余额与 ModelScope 下载带宽限制，改为 0.5B/1.5B/3B/7B-AWQ + DeepSeek API 的尺寸梯度，共 400×5=2000 次推理。
- 复现：`configs/models.json`、`configs/recommendation_v0.json`、`scripts/run_matrix.py`、`scripts/score_matrix.py`、`scripts/recommend.py`、`scripts/make_report_v2.py`；原始输出在 `outputs/matrix/run_20261217/`。
