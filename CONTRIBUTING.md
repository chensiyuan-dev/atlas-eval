# 参与贡献

谢谢你想帮这个项目变得更好。先花两分钟看完下面几条，能省掉来回解释。

## 这个项目在做什么

用自建任务集实测「准确率 / 耗时 / 单次成本」，回答"你的业务场景该用多大的模型"。
**所有结论必须能被别人复现**，这是这个仓库唯一的硬要求。

## 本地怎么跑（不需要 GPU）

```bash
git clone https://github.com/chensiyuan-dev/atlas-eval.git
cd atlas-eval

python tests/test_pipeline.py          # 不需要 pytest，直接跑
# 或者
pip install ruff pytest && ruff check . && pytest
```

CPU 路径（判分、推荐、报告、画图、失败聚类）**零第三方依赖**，只有跑推理才需要 `requirements-gpu.txt`。

## 提 Issue 前

1. 先搜一下有没有重复。
2. **报错请贴终端原文整段**，不要转述、不要只贴最后一行——这个仓库的 FAQ 就是靠原文攒出来的。
3. 说明你的环境：系统、Python 版本、有没有 GPU、`pip list | grep -E "vllm|transformers"` 的结果。

## 提 PR 时请守住四条

1. **不要手改生成物。** `docs/failure_modes.md`、`docs/report_v2.md` 由脚本生成，改了下次重跑就没了。要改内容就改脚本，然后再重跑。
2. **不要动已入库的结果数字。** `outputs/` 下的文件是"结论的证据"，修正要先在 Issue 里说明理由。
3. **新增任务集必须带判分方案**：先写 `docs/<名字>_scoring.md`，再写 `scripts/score_<名字>.py`，并做小样本冒烟。
4. **不要提交密钥。** 裁判 key 只走环境变量 `DEEPSEEK_API_KEY`。仓库里有个测试会扫 `sk-` 明文，过不了 CI。

## 提交信息

用 `类型: 说明` 的格式，类型取 `feat` / `fix` / `docs` / `test` / `ci` / `chore`，例：

```
fix: 裁判缓存键补上 prompt 版本，避免改提示词后命中旧缓存
```

## CI 会检查什么

| 工作流 | 检查内容 |
|---|---|
| `test` | ruff（只拦语法/未定义名）+ pytest（CPU 路径回归，3 个 Python 版本） |
| `cpu-smoke` | 全部脚本可执行、失败聚类重跑结果与入库版本逐字一致 |

两个都绿了才合。CI 挂了先看日志，别急着重推。