# 复现指南：CPU 路径，零依赖、零 API 花费

> 这份文档只做一件事：让另一台没碰过这个仓库的机器，在不装 GPU 依赖、不花一分钱 API 的前提下，从已入库的 `outputs/` 重算出同一份失败分析，并自己判断结果对不对。
> 注意：复现「统计口径」不等于复现「模型结论」。后者要重跑推理，需要 GPU + API key，见 README 的「怎么跑」。

## 0. 什么叫复现成功

跑完第 2 节的第三条命令，终端会打印五行摘要：

```text
总样本 2000 | 通过 788 | 失败 1212
QA LLM 失败 623（归因维度 5 个，命中 1351 次）| keyword 漏词 43
文案失败 333 | 检查项命中 398（仅超长 254 条；超长 305/过短 12）
代码失败 213 | 失败组 6 个
唯一原题例子 42 道
```

同时生成 `docs/failure_modes.md`（约 51.9 KB）。

**这五行数字全对 = 复现成功。** 有一处不对，先别读结论，按第 4 节排查。

## 1. 环境

最低要求：Python 3.10+。判分、推荐、报告、画图、失败聚类**全部只用标准库**，不需要 `pip install` 任何东西。

实测环境（写这份文档时的机器）：

| 项 | 值 |
|---|---|
| 系统 | Windows 11 |
| Python | 3.14 |
| git | 2.56.1.windows.1 |
| 第三方包 | 无 |
| API 花费 | ¥0 |

Windows 上如果第一步就卡在 `Activate.ps1` 被系统禁止运行，见 README 的 FAQ 第 6 条，不要为此去改系统全局执行策略。

## 2. 三条命令（每条都写清它干了什么）

```bash
git clone https://github.com/chensiyuan-dev/atlas-eval.git
cd atlas-eval
```

```bash
# ① 用已有结果重算推荐：读 outputs/，只写推荐结果，不推理、不训练
python scripts/recommend.py --run-dir outputs/matrix/run_20261217
```

```bash
# ② 由汇总数据重出报告：重算 docs/report_v2.md 里的表格数字
python scripts/make_report_v2.py --run-dir outputs/matrix/run_20261217
```

```bash
# ③ 重跑失败聚类：本指南的主角，产出第 0 节那五行 + failure_modes.md
python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 --out docs/failure_modes.md
```

三条都能跑通、第三条打印的数字和第 0 节一致，就算走完 CPU 路径。

## 3. 怎么证明「不是我手改的」

同一个输入跑两次，产物应当逐字节相同。把第二次的结果写到另一个文件，再比哈希：

```bash
python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 --out docs/my_check.md
```

```bash
# Windows PowerShell
Get-FileHash docs/failure_modes.md, docs/my_check.md -Algorithm SHA256

# macOS / Linux
shasum -a 256 docs/failure_modes.md docs/my_check.md
```

两个 SHA256 值必须完全一样。

更省事的一条自检：跑完后看 `git status`。如果输出和仓库里已入库的那份一致，Git 会说 `nothing to commit`；不一致时 `git diff docs/failure_modes.md` 会直接告诉你差了哪几行。

校验完把 `docs/my_check.md` 删掉，它是临时产物，不进仓库。

## 4. 数字对不上时的排查顺序

1. **Python 版本低于 3.10** —— 会直接语法报错，不是数字错。
2. **`outputs/matrix/run_20261217/` 被改过** —— 输入变了，不是脚本的 bug。
3. **不在正确的提交上** —— `git log -1 --oneline` 看 HEAD，和 README 写的版本对一下。

## 5. 这份复现证明什么、不证明什么

- 证明：**统计口径可复算**。同样的 2000 条结果，任何人都能算出 788 通过 / 1212 失败，以及按类别的失败构成。
- 不证明：**模型结论可复现**。重跑推理要 GPU + `DEEPSEEK_API_KEY`，成本见 `docs/cost.md`。
- 不证明：**判分器本身可信**。QA 里需要裁判模型打分的 158 条，归因只能表述为「裁判称 / 裁判认为」，这一点在 `docs/report_v2.md` 与 README 的「结论的可信度」一节已写明。
