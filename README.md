# Atlas · 模型评测与选型

> 一句话：**你的业务场景，到底该用多大的模型？** 我用自建任务集实测「准确率 / 耗时 / 单次成本」，所有数字可复现。

[![cpu-smoke](https://github.com/chensiyuan-dev/atlas-eval/actions/workflows/cpu-smoke.yml/badge.svg)](https://github.com/chensiyuan-dev/atlas-eval/actions/workflows/cpu-smoke.yml)
[![test](https://github.com/chensiyuan-dev/atlas-eval/actions/workflows/test.yml/badge.svg)](https://github.com/chensiyuan-dev/atlas-eval/actions/workflows/test.yml)

- 📄 **在线评测台（可交互调预算）**：https://chensiyuan-dev.github.io/atlas-eval/
- 📊 **当前主报告**：[docs/report_v2.md](docs/report_v2.md)（5 模型 × 3 任务集）
- 🧪 **口径与不确定性说明**：[docs/metrics_notes.md](docs/metrics_notes.md)（**看结论前请先读这一页**）
- 🗓 **完整实施日志**：[CHANGELOG.md](CHANGELOG.md)

---

## 结论先说

按 **50% / 65% / 70%** 三档质量门槛（QA / 商品文案 / 代码修复）：

| 场景 | 唯一过线模型 | 准确率 | 本地最强（7B AWQ） | 本地成本优势 |
|---|---|---|---|---|
| 客服问答 QA | DeepSeek-V3 API | 74.0% | 37.0% | 约 1/35 |
| 商品文案 | DeepSeek-V3 API | 92.0% | 43.0% | 约 1/12 |
| 代码修复 | DeepSeek-V3 API | 92.0% | 68.0% | 约 1/8 |

一句话解读：**本地小模型便宜一到两个数量级，但在三套任务上都过不了质量线**——这就是"够用且最便宜"这句话在本次实测里的答案。

> ⚠️ 样本量有限（每套 100–200 条），"唯一过线"是**在本次门槛与本次任务集下**的结论，不是说这些模型客观上只能如此。具体区间见 [docs/metrics_notes.md](docs/metrics_notes.md)。

---

## 怎么跑（CPU 路径不需要装任何东西）

判分、推荐、报告、画图、失败聚类**全部只用 Python 标准库**，Python 3.10+ 即可：

```bash
git clone https://github.com/chensiyuan-dev/atlas-eval.git
cd atlas-eval

# 1) 复用已有结果，重算推荐
python scripts/recommend.py --run-dir outputs/matrix/run_20261217

# 2) 由汇总数据重出报告
python scripts/make_report_v2.py --run-dir outputs/matrix/run_20261217

# 3) 重跑失败聚类（不需要 GPU / API）
python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 --out docs/failure_modes.md
```

要**真的跑一次推理**才需要 GPU 依赖（`requirements-gpu.txt`，vLLM + 一张 NVIDIA 卡）：

```bash
python scripts/atlas_cli.py single --taskset data/qa_v1.jsonl --gpu-price <实时时租价>
```

判分若要用 LLM 裁判，设一个环境变量即可（不设就用规则判分）：

```bash
export DEEPSEEK_API_KEY=sk-xxx    # Windows PowerShell: $env:DEEPSEEK_API_KEY="sk-xxx"
```

---

## 仓库结构

```
data/         三套任务集：qa_v1(200) / copywriting_v1(100) / codefix_v1(100)，均为 jsonl
configs/      models.json（5 模型配置）・recommendation_v0.json（门槛）
scripts/      推理 → 判分 → 推荐 → 报告 → 失败聚类，一条链
outputs/      已入库的完整结果（可直接复算，不必重跑）
docs/         报告（v1/v2）・评测台网页・设计文档・失败分析・成本账
tests/        CPU 路径回归测试（pytest）
```

入口都在 `scripts/`，最省事的是统一 CLI：

| 命令 | 作用 |
|---|---|
| `atlas_cli.py single` | 单任务集：推理 → 判分 → 三指标 |
| `atlas_cli.py matrix` | 多模型 × 多任务集，出 `matrix_summary.json` |
| `atlas_cli.py report` | 只重算推荐 + 重出报告（CPU 可跑） |

---

## 结论的可信度：三个必须先说明的口径

1. **0.36 不是一个判分器给出的。** QA 200 条里，42 条是关键词可判的简单题（准确率 0.9286），158 条是需要裁判模型打分的复杂题（0.2089），合并才 72/200 = 0.36。两个数字对应**两批不相交的题**，不构成"两套判分器打架"。
2. **成本分两种，别混。** 「推理成本」才是选型单价（¥0.1956 / 200 条 ≈ ¥0.00098 / 条）；「评测开销」（裁判 API ¥0.13995，占 41.7%）是**我评测时花的钱**，不该算进模型报价。
3. **样本量有限。** 总准确率的 95% 区间约为 29.7%–42.9%；分到单个类别只有 20–40 条，区间宽度可达 ±15 个百分点。**结论看趋势，不要拿小数点后两位做决策。**

详细推导、逐类别区间与成本拆分见 [docs/metrics_notes.md](docs/metrics_notes.md)。

## 已知局限

- 未覆盖：多轮对话、长视频/图片理解、RAG 检索质量、Agent 工具调用成功率——问这些会被评测台明确拒绝推荐，不会硬给结论。
- 推理耗时在单卡串行、单一机型（RTX 6000D 84GB）上测得，换卡会变。
- 计划 3000 次推理，实际 2000 次（5 模型 × 400 条），差异已写进报告"局限"章节，不抹平。

---

## 许可与参与

- 代码 MIT，见 [LICENSE](LICENSE)。
- 想提问题或改进？先读 [CONTRIBUTING.md](CONTRIBUTING.md)。
- 复现踩过的坑都在 [docs/pitfalls.md](docs/pitfalls.md) 和下面的 FAQ 里，**先读能省一小时**。

<details>
<summary><b>FAQ / 常见报错（6 条真实报错原文）</b></summary>

### 1. pip 安装 vLLM 超时：`ReadTimeoutError`

```text
ReadTimeoutError: HTTPSConnectionPool(host='mirrors.aliyun.com', port=443): Read timed out.
```

默认 15 秒超时，大 wheel 下不完就断流。换清华源并加大超时：

```bash
pip install -r requirements-gpu.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60
```

### 2. AutoDL 学术加速停止维护

```text
由于学术加速存在安全漏洞，即日起AutoDL停止维护学术加速，建议您使用三方资源：
GitHub: https://ghproxy.com/ ；HuggingFace: https://hf-mirror.com/
```

改用实测可用的镜像前缀：

```bash
curl -o qa_v0.jsonl https://ghfast.top/https://raw.githubusercontent.com/chensiyuan-dev/atlas-eval/main/data/qa_v0.jsonl
```

### 3. vLLM 0.11.0 与 transformers 5.x 不兼容

```text
AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
```

锁定 `transformers==4.57.1`（`requirements-gpu.txt` 已固定）：

```bash
pip install transformers==4.57.1 -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60
```

### 4. git 拉仓库报 SSL 证书错误

```text
fatal: unable to access 'https://github.com/chensiyuan-dev/atlas-eval.git/': SSL certificate OpenSSL verify result: unable to get local issuer certificate (20)
```

长期做法是更新 Git / 系统根证书；确认网络可信时可临时：

```bash
git -c http.sslVerify=false clone https://github.com/chensiyuan-dev/atlas-eval.git
```

### 5. 本地没有 GPU 却 `import vllm`

```text
ModuleNotFoundError: No module named 'vllm'
```

本地只跑判分/推荐/报告/画图，别碰推理脚本。

### 6. Windows 下激活 `.venv` 报「禁止运行脚本」

```text
.\.venv\Scripts\Activate.ps1 : 无法加载文件 C:\...\atlas-eval\.venv\Scripts\Activate.ps1，因为在此系统上禁止运行脚本。
    + CategoryInfo          : SecurityError: (:) []，PSSecurityException
    + FullyQualifiedErrorId : UnauthorizedAccess
```

Windows PowerShell 默认执行策略是 Restricted，不允许运行任何 `.ps1`，虚拟环境自带的激活脚本也在其中。只在当前窗口放开（关掉窗口就失效，不改系统全局设置）：

```bash
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

激活成功标志：提示符前面出现 `(.venv)`。

</details>

---

进度日志（哪一天做了什么、对应 12 个月计划里的哪个节点）已移到 [CHANGELOG.md](CHANGELOG.md)。README 只留"是什么 / 怎么跑 / 结论和边界"。
