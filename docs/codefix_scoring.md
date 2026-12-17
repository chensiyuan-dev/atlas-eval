# 第 3 套任务集「代码修复 v1」设计与测试判分规则

> 对应计划1 2027-02 W2：设计第 3 套任务集——代码修复（给定坏函数 + 报错，输出补丁，用测试判定）。
> 任务集文件：`data/codefix_v1.jsonl`；测试判分脚本：`scripts/score_codefix.py`。

## 1. 任务集概览

| 项目 | 设计 |
|---|---|
| 条数 | 100 条（id 1–100），100 个不同函数名 |
| 语言 | Python（标准库，无需第三方依赖） |
| Bug 类型 | 25 类 × 4 条：累加器重置 / range 边界 / 切片边界 / 空输入 / None 处理 / 可变默认参数 / 浅拷贝 / 整除精度 / split 空白 / 正则边界 / 字典缺键 / 大小写敏感 / 异常处理 / 排序方向 / 去重保序 / 递归基例 / 浮点精度 / 遍历修改列表 / 布尔逻辑 / 闭包延迟绑定 / 类型转换 / 字符串处理 / 字典计数 / 日期格式 / 边界取整 |
| 输入 | 有 bug 的函数代码 + 运行测试时的真实报错最后一行 |
| 输出 | 修复后的完整 Python 代码（保持函数名与参数不变） |
| 判分 | `test`：把模型代码与隐藏测试拼在一起，在独立子进程执行；测试全过记 1，否则 0 |

## 2. 每条数据的字段

| 字段 | 含义 |
|---|---|
| `id` | 编号 1–100 |
| `category` | Bug 类型（25 类） |
| `title` | 一句话描述 bug 现象 |
| `language` | 固定 `python` |
| `entrypoint` | 函数名（判分只要求测试通过，不强制检查函数名，但提示词要求保持不变） |
| `buggy_code` | 有 bug 的原始函数代码 |
| `error` | 构建时跑测试捕获到的真实报错最后一行（如 `AssertionError: expected 60, got 30`） |
| `input` | 直接喂给模型的提示词：修复要求 + `buggy_code` + `error` |
| `tests` | 隐藏可执行测试：若干条 `check(actual, expected)` 断言（`check` 由判分脚本注入） |
| `reference_fix` | 参考修复代码（构建时验证必过全部测试，不会展示给模型） |
| `judge` | 固定 `test` |

## 3. 测试判分规则

1. 读取模型回答 `output`，若包含 Markdown 代码围栏（` ```python ... ``` `）先剥离围栏。
2. 把「模型代码 + `check` 断言辅助函数 + 该条 `tests`」写入独立 `python -c` 子进程执行，超时 5 秒。
3. 退出码为 0（全部断言通过）→ `score=1`；否则 `score=0`，`detail.error` 记录失败的最后一行报错（超时记 `timeout>5s`）。
4. 未提交的 id 记 `status=missing`，不计入分母。
5. 汇总输出 `accuracy_overall` 与 `accuracy_by_category`（25 类）。

`check` 辅助函数定义：

```python
def check(actual, expected):
    assert actual == expected, f"expected {expected!r}, got {actual!r}"
```

## 4. 数据质量保证

- 构建脚本逐条执行验证：`buggy_code + tests` 必须失败，`reference_fix + tests` 必须通过；任一条不满足就中止生成。
- `scripts/score_codefix.py --check-dataset` 会重新独立校验全部 100 条（8 并发子进程）：格式、id 唯一、25 类各 4 条、函数名不重复，以及「坏代码必挂、参考修复必过」。
- 测试值避免依赖浮点展示差异；所有期望值为精确整数/字符串/列表或明确四舍五入结果。
- 隐藏测试不包含在 `input` 中，模型只能看到 `buggy_code` 与真实报错最后一行。

## 5. 用法

```bash
# 1) 校验任务集（会实际执行 100×2 次小测试，约十几秒）
python scripts/score_codefix.py --check-dataset

# 2) 给模型输出打分（answers JSONL 每行 {"id":1,"output":"..."}）
python scripts/score_codefix.py --answers outputs/codefix_answers.jsonl \
    --out outputs/codefix_scores.jsonl
```

## 6. 本地验证记录（2026-12-17）

- `--check-dataset`：`DATASET OK: 100 items, 25 categories x 4, buggy fail + reference pass all verified`。
- 判分器冒烟：id 1 参考修复（带 Markdown 代码围栏）判 1；id 2 原始坏代码判 0（`AssertionError: expected 240, got 70`）。
- 局限：当前用 `exec` 级别的纯函数断言，不测 I/O、类设计、多文件项目；每条只覆盖一个函数、1–3 个断言，适合 3000 次推理对比，不等价于真实仓库级修复。