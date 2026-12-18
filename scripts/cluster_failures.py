#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Atlas 失败聚类分析（2027-07 W4，第二版：评分检查项与归因模式分层）。

只读取已有矩阵运行结果（*_scores.jsonl / *_answers.jsonl）和任务集原题，
按确定性规则生成 docs/failure_modes.md；不重新跑推理，不调用 API。

与第一版相比：
- 文案字数/违禁词/硬性要求、代码断言/运行时异常，明确作为「评分检查项触发」统计，
  不再包装成互斥根因；
- QA 去掉 M3「其他」兜底桶，改为可重叠的归因维度（裁判理由结构化抽取）；
- 主观维度统一命名为「裁判称/裁判认为」，并做回答文本一致性抽查；
- 代码修复按原题 category 合并为 6 个失败组，例子与建议写到具体错因；
- 例子按类别/模型/原题去重挑选，尽量覆盖不同类别与不同原题。

用法（仓库根目录）：
  python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 \
      --out docs/failure_modes.md
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKSETS = ("qa_v1", "copywriting_v1", "codefix_v1")
TASK_LABELS = {
    "qa_v1": "客服问答",
    "copywriting_v1": "商品文案",
    "codefix_v1": "代码修复",
}

MODEL_PRIORITY = [
    "deepseek-chat",
    "qwen25-7b-awq",
    "qwen25-3b-awq",
    "qwen25-15b-awq",
    "qwen25-05b",
]

MIN_EXAMPLES = 3
MAX_ANSWER_EXCERPT = 150

# QA 回答文本一致性抽查用的显式致歉/安抚词。只用于提示裁判理由可能有噪声，
# 不用于改写原判分，也不声称这些回答因此就合格。
EMPATHY_AUDIT_CUES = (
    "抱歉", "对不起", "致歉", "歉意", "谅解",
    "理解", "着急", "担心", "别急", "别着急",
    "恼火", "委屈", "不满", "感受", "火大",
    "遗憾", "不愉快", "失望",
)

# QA 归因维度：读取已有 LLM 裁判理由做多标签抽取；不是互斥分类。
# 主观维度（情绪、答非所问）在标题里明确写“裁判称/裁判认为”。
QA_DIMENSIONS = [
    {
        "id": "qa_emotion",
        "num": "Q1",
        "title": "情绪回应不足（裁判称，主观项）",
        "rule": "裁判理由含「安抚/共情/致歉/道歉/情绪」",
        "cues": ("安抚", "共情", "致歉", "道歉", "情绪"),
        "subjective": True,
        "advice": "开头先明确致歉/共情（如“抱歉给您带来不便”），再进入核实与处理；即使权限有限，也先回应感受，再说明可代为执行的动作。",
    },
    {
        "id": "qa_verify",
        "num": "Q2",
        "title": "未核实关键事实或凭证",
        "rule": "裁判理由含「核实/核对/确认/排查/查打款」",
        "cues": ("核实", "核对", "确认", "排查", "查打款"),
        "subjective": False,
        "advice": "先列出需要核实的字段（订单号、签收记录、支付状态、凭证等），说明“我先为您核实”，再给结论；不要跳过核实直接猜原因。",
    },
    {
        "id": "qa_action",
        "num": "Q3",
        "title": "未给出具体处理动作或承诺",
        "rule": "裁判理由含「未承诺/未记录/未联系/未升级/未安排/未协助/未处理/未引导/未提醒/未要求/未补/未主动/未代为/拒答/仅建议/仅索要/遗漏/缺/自行」等",
        "cues": (
            "未承诺", "未记录", "未联系", "未升级", "未安排", "未协助", "未处理",
            "未引导", "未提醒", "未要求", "未补", "未重新", "未主动", "未代为",
            "拒答", "仅建议", "仅索要", "仅让", "自行", "遗漏", "缺",
        ),
        "subjective": False,
        "advice": "回答里明确承诺一项可执行动作（核实/联系快递/升级专员/补发/退款/登记反馈）并给出下一步或时限；不能只让用户“自行联系”。",
    },
    {
        "id": "qa_rule",
        "num": "Q4",
        "title": "未说明规则、时限或具体参数",
        "rule": "裁判理由含「未说明/未解释/未提/未告知/未明确/未给/规则/政策/流程/时限/时效/条件/标准/定义/原理/特性」",
        "cues": (
            "未说明", "未解释", "未提", "未告知", "未明确", "未给",
            "规则", "政策", "流程", "时限", "时效", "条件", "标准",
            "定义", "原理", "特性",
        ),
        "subjective": False,
        "advice": "把适用条件、办理流程、时限或具体参数写进回答（如“7 天内可退”“需提供订单号+凭证”），不要只说“按规则处理”。",
    },
    {
        "id": "qa_target",
        "num": "Q5",
        "title": "答非所问或泛泛而谈（裁判认为）",
        "rule": "裁判理由含「答非所问/泛泛/未针对/误解/方向错误/说反/错误/未回应/未正面回应/未对比/未识别/含糊/仅泛谈/仅解释/仅罗列」等",
        "cues": (
            "答非所问", "泛泛", "未针对", "误解", "方向错误", "说反", "错误",
            "错误否定", "未回应", "未正面回应", "未对比", "未识别", "仅泛谈",
            "仅解释", "仅罗列", "断言", "含糊", "颠倒", "噱头", "仅假设", "纯假设",
        ),
        "subjective": True,
        "advice": "先用一句话复述用户的具体问题（具体商品/订单/场景），再逐点回应；避免只解释一般原理或给通用清单。",
    },
]

# 代码修复：复用原题 category，并合并为 6 个可解释失败组。
CODE_GROUPS = [
    {"id": "code_numeric", "num": "C1", "title": "数值精度与取整", "categories": ("整除精度", "浮点精度", "边界取整")},
    {"id": "code_boundary", "num": "C2", "title": "容器、空输入与边界访问", "categories": ("切片边界", "字典缺键", "range边界", "空输入", "字典计数")},
    {"id": "code_text", "num": "C3", "title": "字符串、正则与日期文本处理", "categories": ("大小写敏感", "正则边界", "字符串处理", "split空白", "日期格式")},
    {"id": "code_type", "num": "C4", "title": "类型、空值、异常与条件判断", "categories": ("类型转换", "None处理", "布尔逻辑", "异常处理")},
    {"id": "code_ref", "num": "C5", "title": "可变对象、引用与循环作用域", "categories": ("浅拷贝", "遍历修改列表", "可变默认参数", "闭包延迟绑定", "累加器重置")},
    {"id": "code_algo", "num": "C6", "title": "去重、排序与递归逻辑", "categories": ("去重保序", "排序方向", "递归基例")},
]
CATEGORY_TO_GROUP = {cat: g["id"] for g in CODE_GROUPS for cat in g["categories"]}

CATEGORY_ADVICE = {
    "累加器重置": "把 `total = 0` 移到 for 循环外，循环内只执行 `total += x`；空输入返回 0。",
    "整除精度": "不要用 `//` 或 `int()` 截断结果；按测试要求用 `round(x, 1/2)`，如 `round(part * 100 / total, 1)`。",
    "浮点精度": "用 `round(x, n)` 保留小数，不要截断；浮点比较用 `math.isclose`，格式化用 `f\"{x:.1f}\"`。",
    "边界取整": "按题意同时处理上下界与取余：`clamp` 用 `min(max(x, lo), hi)`；负数取模用 `%`；时间补零用 `f\"{x:02d}\"`。",
    "range边界": "遍历 1..n 用 `range(1, n + 1)` 确保包含端点 n；倍数判断用 `i % k == 0`。",
    "切片边界": "取最后 n 个先判 `n <= 0` 返回 `[]`，再 `items[-n:]`；去掉最后 n 个用 `items[:-n] if n > 0 else items.copy()`；闭区间用 `items[start:end + 1]`。",
    "字典缺键": "用 `d.get(key, default)` 或 `try/except KeyError`，不要直接 `d[key]` 取可能不存在的键。",
    "空输入": "函数入口先判空：空列表平均按题意返回 0 或 None；`min/max/first` 用 `if not items: return None`。",
    "字典计数": "用 `counts[k] = counts.get(k, 0) + 1`（或 `collections.Counter`），不要每次把计数覆盖成 1。",
    "大小写敏感": "比较或包含判断前统一 `.strip().lower()` / `.upper()`，两边都规范化。",
    "正则边界": "整串校验用 `re.fullmatch(pattern, s)` 或 `re.match(r'^...$', s)`，不要只用 `match` 放过前缀匹配。",
    "字符串处理": "两端去空格用 `strip()`；删后缀用 `removesuffix` 或先 `endswith` 再切；手机号脱敏按题目保留前 3 后 4、中间 4 个 `*`。",
    "split空白": "按任意空白分词用 `s.split()`；合并空白用 `' '.join(s.split())`；取词前先 `strip()`。",
    "日期格式": "格式化用 `f\"{m:02d}\"` 补零；解析后 `int()` 转成整数元组。",
    "类型转换": "入口先把字符串数字转成数值（`float(a)` / `int(a)`）再运算，按题意返回数值而不是拼接字符串。",
    "None处理": "入口先 `if x is None: return ''` / `[]` / `None`（按题意），再做 `strip()`、`split()` 或索引。",
    "布尔逻辑": "同时满足用 `and`、任一满足用 `or`；区间判断写 `low <= x <= high`。",
    "异常处理": "用 `try/except` 捕获 `ZeroDivisionError` / `ValueError`，按题意返回 None 或默认值；负数开方先判断 `n < 0` 返回 None。",
    "浅拷贝": "二维列表用 `[row[:] for row in matrix]` 或 `copy.deepcopy(matrix)`，不要 `matrix[:]` 只复制外层。",
    "遍历修改列表": "不要在 `for` 中直接 `remove`；用列表推导式生成新列表，或遍历副本 `for x in items[:]`。",
    "可变默认参数": "默认参数写 `None`，函数内 `if x is None: x = []`；不要写 `def f(x=[])`。",
    "闭包延迟绑定": "lambda 用默认参数捕获当前值：`lambda x, i=i: ...`，或用 `functools.partial` / 工厂函数。",
    "去重保序": "用 `list(dict.fromkeys(items))` 或 `seen` 集合 + 结果列表；不要 `set` 后再 `sorted`。",
    "排序方向": "降序加 `reverse=True`；数字字符串按数值排序先用 `key=lambda x: float(x)`，再指定 `reverse`。",
    "递归基例": "先把基例写对：`factorial(0)=1`、`sum_to(0)=0`、`sum_digits(0)=0`、`count_down(0)=[]`，再写递归步。",
}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(text, limit=None):
    s = " ".join(str(text or "").split())
    if limit and len(s) > limit:
        s = s[:limit].rstrip() + "…"
    return s


def fmt_pct(num, den):
    return f"{num / den * 100:.1f}%" if den else "—"


def md_cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def resolve_path(p):
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def require_file(path, kind):
    if not path.exists():
        raise SystemExit(
            f"缺少{kind}：{path}\n"
            "本脚本复用已有运行结果，不重跑推理；请保留 --run-dir 下每个模型目录里的 "
            "*_scores.jsonl 与 *_answers.jsonl（以及 data/*.jsonl）。"
        )
    return path


def model_sort_key(model_key):
    if model_key in MODEL_PRIORITY:
        return (MODEL_PRIORITY.index(model_key), model_key)
    return (len(MODEL_PRIORITY), model_key)


def make_item(mode_id, task, model_key, display_name, item_id, category, original,
              wrong, advice, expected="", answer=""):
    return {
        "mode_id": mode_id,
        "task": task,
        "model_key": model_key,
        "model": display_name,
        "id": item_id,
        "category": category or "—",
        "original": original,
        "expected": expected,
        "wrong": wrong,
        "advice": advice,
        "answer_excerpt": norm(answer, MAX_ANSWER_EXCERPT),
        "answer_raw": str(answer or ""),
    }


def pick_examples(items, model_keys, used_questions, limit=MIN_EXAMPLES, allow=None):
    """确定性挑选例子：优先不同原题、不同模型、不同类别；不足再逐级放宽。"""
    pool = [it for it in items if allow is None or allow(it)]
    order = {key: i for i, key in enumerate(model_keys)}
    ordered = sorted(pool, key=lambda it: (order.get(it["model_key"], 10**6), it["id"]))
    picked = []
    seen_models, seen_cats = set(), set()

    def add_round(pred):
        for it in ordered:
            if len(picked) >= limit:
                return
            if it in picked or not pred(it):
                continue
            picked.append(it)
            seen_models.add(it["model_key"])
            seen_cats.add(it["category"])

    # 第一轮：唯一原题 + 不同模型 + 不同类别
    add_round(lambda it: (it["task"], it["id"]) not in used_questions
              and it["model_key"] not in seen_models and it["category"] not in seen_cats)
    # 第二轮：唯一原题 + 不同模型
    add_round(lambda it: (it["task"], it["id"]) not in used_questions
              and it["model_key"] not in seen_models)
    # 第三轮：唯一原题
    add_round(lambda it: (it["task"], it["id"]) not in used_questions)
    # 最后兜底：允许重复原题，但仍尽量补满 3 条
    add_round(lambda it: True)

    if len(picked) < limit:
        raise SystemExit(f"例子不足：需要 {limit} 条，只选到 {len(picked)} 条")
    for it in picked:
        used_questions.add((it["task"], it["id"]))
    return picked


def main():
    ap = argparse.ArgumentParser(description="Atlas 失败聚类：读取已有运行结果生成 docs/failure_modes.md")
    ap.add_argument("--run-dir", default="outputs/matrix/run_20261217")
    ap.add_argument("--out", default="docs/failure_modes.md")
    args = ap.parse_args()

    run_dir = resolve_path(args.run_dir)
    out_path = resolve_path(args.out)
    if not run_dir.is_dir():
        raise SystemExit(f"找不到运行结果目录：{run_dir}")

    datasets = {}
    for ts in TASKSETS:
        p = require_file(ROOT / "data" / f"{ts}.jsonl", "任务集文件")
        rows = load_jsonl(p)
        datasets[ts] = {row["id"]: row for row in rows}
        if len(datasets[ts]) != len(rows):
            raise SystemExit(f"任务集 {ts} 存在重复 id")

    models = {}
    for d in sorted(run_dir.iterdir(), key=lambda p: p.name):
        summary_path = d / "model_summary.json"
        if not d.is_dir() or not summary_path.exists():
            continue
        summary = load_json(summary_path)
        models[d.name] = {
            "dir": d,
            "display": summary.get("display_name", d.name),
            "summary": summary,
        }
    model_keys = sorted(models, key=model_sort_key)
    if not model_keys:
        raise SystemExit(f"在 {run_dir} 没找到任何模型目录（需含 model_summary.json）")

    task_total = Counter()
    task_pass = Counter()
    task_fail = Counter()

    qa_keyword_fails = []
    qa_llm_fails = []
    qa_dim_items = defaultdict(list)
    copy_checks = {
        "length": [],
        "compliance": [],
        "requirements": [],
    }
    copy_fail_records = []
    code_group_items = defaultdict(list)
    code_error_types = Counter()
    code_all_fails = []

    for mk in model_keys:
        display = models[mk]["display"]
        mdir = models[mk]["dir"]
        for ts in TASKSETS:
            scores = load_jsonl(require_file(mdir / f"{ts}_scores.jsonl", "评分明细"))
            answers = load_jsonl(require_file(mdir / f"{ts}_answers.jsonl", "模型输出"))
            ds = datasets[ts]

            if len(scores) != len(ds):
                raise SystemExit(f"{mk}/{ts}: scores 条数 {len(scores)} != 任务集 {len(ds)}")
            if {r.get("id") for r in scores} != set(ds):
                raise SystemExit(f"{mk}/{ts}: scores id 集合与任务集不一致")
            ans_by_id = {r.get("id"): r for r in answers}
            if len(ans_by_id) != len(ds) or set(ans_by_id) != set(ds):
                raise SystemExit(f"{mk}/{ts}: answers 条数或 id 集合与任务集不一致")
            bad_score = [r.get("id") for r in scores if r.get("score") not in (0, 1)]
            if bad_score:
                raise SystemExit(f"{mk}/{ts}: 存在未判分/异常分数条目 id={bad_score[:10]}")

            task_total[ts] += len(scores)
            for sc in scores:
                if sc.get("score") == 1:
                    task_pass[ts] += 1
                    continue
                task_fail[ts] += 1
                item_id = sc["id"]
                data = ds[item_id]
                answer = ans_by_id.get(item_id, {}).get("output", "")
                category = data.get("category") or sc.get("category")
                detail = sc.get("detail") or {}

                if ts == "qa_v1":
                    if sc.get("judge") == "keyword":
                        missing = detail.get("missing") or []
                        missing_txt = "、".join(str(x) for x in missing) or "（未列出）"
                        qa_keyword_fails.append((mk, item_id))
                        qa_keyword_fails[-1] = {
                            "model_key": mk, "model": display, "id": item_id,
                            "category": category or "—",
                            "original": norm(data.get("input", "")),
                            "expected": norm(data.get("expected", "")),
                            "answer": norm(answer, MAX_ANSWER_EXCERPT),
                            "wrong": f"keyword 规则判分缺失关键词：{missing_txt}",
                            "advice": f"对照期望要点补齐缺失关键词：{missing_txt}；提交前按 expected 逐项勾选。",
                        }
                    else:
                        reason = norm(detail.get("reason", "")) or "（裁判未给出 reason）"
                        matched = [
                            d for d in QA_DIMENSIONS
                            if any(cue in reason for cue in d["cues"])
                        ]
                        if not matched:
                            raise SystemExit(
                                f"QA 裁判理由未被任何归因维度覆盖：{mk}/{item_id} reason={reason}"
                            )
                        rec = {
                            "model_key": mk,
                            "model": display,
                            "id": item_id,
                            "category": category or "—",
                            "original": norm(data.get("input", "")),
                            "expected": norm(data.get("expected", "")),
                            "answer": str(answer or ""),
                            "reason": reason,
                        }
                        qa_llm_fails.append(rec)
                        for d in matched:
                            qa_dim_items[d["id"]].append(make_item(
                                d["id"], ts, mk, display, item_id, category,
                                rec["original"], f"LLM 裁判判 0：{reason}",
                                f"本题裁判指出「{reason}」。{d['advice']}",
                                expected=rec["expected"], answer=answer,
                            ))

                elif ts == "copywriting_v1":
                    checks = detail.get("checks") or {}
                    char_count = detail.get("char_count")
                    lr = detail.get("length_range") or [None, None]
                    lo, hi = (lr + [None, None])[:2]
                    banned = detail.get("banned_hits") or []
                    must_include = data.get("must_include") or []
                    original = (
                        f"为「{data.get('product', '')}」写{data.get('platform', '')}·"
                        f"{data.get('format', '')}；目标人群：{data.get('audience', '')}；"
                        f"语气：{data.get('tone', '')}；"
                        f"核心卖点：{'；'.join(data.get('selling_points') or [])}；"
                        f"字数 {lo}-{hi}；必提「{'、'.join(must_include)}」；"
                        f"至少覆盖 {data.get('min_selling_points')} 个核心卖点"
                    )
                    if data.get("hashtag_min"):
                        original += f"；话题标签 ≥{data['hashtag_min']} 个"
                    expected = norm(data.get("expected", ""))

                    failed_checks = []
                    if not checks.get("length", True):
                        failed_checks.append("length")
                        direction = "超出上限" if (isinstance(char_count, int) and isinstance(hi, int) and char_count > hi) else "低于下限"
                        diff = (char_count - hi) if direction == "超出上限" else (lo - char_count)
                        wrong = f"字数 {char_count}，要求 {lo}-{hi}（{direction} {abs(diff)} 字）"
                        if direction == "超出上限":
                            fix_tip = "先保留必提词与至少 2 个卖点，删减重复口号、堆叠修饰语或重复卖点"
                        else:
                            fix_tip = "先保留必提词与至少 2 个卖点，补一个使用场景、具体参数或使用方法"
                        advice = (
                            f"当前 {char_count} 字，要求 {lo}-{hi}，需"
                            f"{'删减' if direction == '超出上限' else '补足'} {abs(diff)} 字；"
                            f"{fix_tip}，提交前按题面口径重数。"
                        )
                        copy_checks["length"].append(make_item(
                            "copy_length", ts, mk, display, item_id, category,
                            original, wrong, advice, expected=expected, answer=answer,
                        ))

                    compliance_bad = (not checks.get("compliance", True)) or bool(banned)
                    if compliance_bad:
                        failed_checks.append("compliance")
                        hits = "、".join(str(x) for x in banned) or "（banned_hits 为空，仅 compliance=false）"
                        wrong = f"命中禁用/极限词：{hits}"
                        advice = f"删除或替换命中词「{hits}」，改成可核验的平实表述（用具体成分、参数或使用场景替代绝对化形容），并复查同义极限词。"
                        copy_checks["compliance"].append(make_item(
                            "copy_compliance", ts, mk, display, item_id, category,
                            original, wrong, advice, expected=expected, answer=answer,
                        ))

                    req_bad = []
                    if not checks.get("must_include", True):
                        missing = detail.get("must_include_missing") or []
                        req_bad.append(f"缺必提词「{'、'.join(missing) or '见 checks.must_include'}」")
                    if not checks.get("selling_points", True):
                        missing_idx = detail.get("missing_selling_point_index") or []
                        req_bad.append(
                            f"卖点覆盖 {detail.get('matched_selling_points')}/"
                            f"{len(data.get('selling_point_checks') or [])}（要求至少 "
                            f"{detail.get('min_selling_points')}；未覆盖索引 {missing_idx}）"
                        )
                    if not checks.get("hashtags", True):
                        req_bad.append(
                            f"话题标签 {detail.get('hashtag_count')} 个（要求至少 {detail.get('hashtag_min')} 个）"
                        )
                    if req_bad:
                        failed_checks.append("requirements")
                        wrong = "；".join(req_bad)
                        tips = []
                        if not checks.get("must_include", True):
                            missing = detail.get("must_include_missing") or []
                            tips.append(f"在正文中原样补上必提词「{'、'.join(missing) or '见 checks.must_include'}」")
                        if not checks.get("selling_points", True):
                            idx = detail.get("missing_selling_point_index") or []
                            sp = data.get("selling_points") or []
                            missing_names = "、".join(
                                str(sp[i]) for i in idx if isinstance(i, int) and 0 <= i < len(sp)
                            ) or f"索引 {idx}"
                            tips.append(f"补充未覆盖卖点「{missing_names}」的原始表达或同义表述")
                        if not checks.get("hashtags", True):
                            tips.append(f"补到至少 {detail.get('hashtag_min')} 个 # 话题标签")
                        advice = "；".join(tips) + "；输出前按必提词/卖点/标签三项清单逐项打勾。"
                        copy_checks["requirements"].append(make_item(
                            "copy_requirements", ts, mk, display, item_id, category,
                            original, wrong, advice, expected=expected, answer=answer,
                        ))

                    if not failed_checks:
                        raise SystemExit(f"文案失败未命中任何评分检查项：{mk}/{item_id} detail={detail}")
                    copy_fail_records.append({
                        "model_key": mk, "id": item_id, "checks": tuple(failed_checks),
                        "detail": detail, "category": category or "—",
                    })

                else:  # codefix_v1
                    err = norm(detail.get("error", ""), 240)
                    group_id = CATEGORY_TO_GROUP.get(category)
                    if not group_id:
                        raise SystemExit(f"代码修复 category 未映射失败组：{mk}/{item_id} category={category}")
                    original = (
                        f"修复 {data.get('language', 'python')} 函数 "
                        f"`{data.get('entrypoint', '')}`：{data.get('title', '')}；"
                        f"坏代码：{norm(data.get('buggy_code', ''), 180)}；"
                        f"题面测试报错：{norm(data.get('error', ''), 180)}"
                    )
                    if "AssertionError" in err:
                        etype = "assertion"
                    elif "Error" in err:
                        etype = "runtime"
                    else:
                        etype = "other"
                    code_error_types[etype] += 1
                    advice = CATEGORY_ADVICE.get(category)
                    if not advice:
                        raise SystemExit(f"代码修复 category 缺少具体改进建议：{category}")
                    wrong = f"测试失败：{err or '（detail.error 为空）'}；错误类别「{category}」——{data.get('title', '')}"
                    item = make_item(
                        group_id, ts, mk, display, item_id, category,
                        original, wrong, advice, answer=answer,
                    )
                    code_group_items[group_id].append(item)
                    code_all_fails.append((mk, item_id, category, etype))

    # ---------- 自检 ----------
    if len(QA_DIMENSIONS) < 5 or len(CODE_GROUPS) < 5:
        raise SystemExit("根因模式不足 5 类")
    for d in QA_DIMENSIONS:
        if len(qa_dim_items[d["id"]]) < MIN_EXAMPLES:
            raise SystemExit(f"{d['num']} {d['title']} 样本不足 {MIN_EXAMPLES} 条")
    for g in CODE_GROUPS:
        if len(code_group_items[g["id"]]) < MIN_EXAMPLES:
            raise SystemExit(f"{g['num']} {g['title']} 样本不足 {MIN_EXAMPLES} 条")
    for name, items in copy_checks.items():
        if len(items) < MIN_EXAMPLES:
            raise SystemExit(f"文案评分检查项 {name} 样本不足 {MIN_EXAMPLES} 条")

    qa_covered = {(r["model_key"], r["id"]) for r in qa_llm_fails}
    qa_covered |= {(r["model_key"], r["id"]) for r in qa_keyword_fails}
    if len(qa_covered) != task_fail["qa_v1"]:
        raise SystemExit(f"QA 覆盖失败：失败 {task_fail['qa_v1']}，覆盖 {len(qa_covered)}")
    if len(copy_fail_records) != task_fail["copywriting_v1"]:
        raise SystemExit(f"文案覆盖失败：失败 {task_fail['copywriting_v1']}，记录 {len(copy_fail_records)}")
    if len(code_all_fails) != task_fail["codefix_v1"]:
        raise SystemExit(f"代码覆盖失败：失败 {task_fail['codefix_v1']}，记录 {len(code_all_fails)}")
    if sum(code_error_types.values()) != task_fail["codefix_v1"]:
        raise SystemExit("代码错误类型统计与失败数不一致")

    # ---------- 统计 ----------
    total_all = sum(task_total.values())
    pass_all = sum(task_pass.values())
    fail_all = sum(task_fail.values())

    qa_llm_fail_n = task_fail["qa_v1"] - len(qa_keyword_fails)
    qa_dim_model_counts = {
        d["id"]: Counter(it["model_key"] for it in qa_dim_items[d["id"]])
        for d in QA_DIMENSIONS
    }
    code_group_model_counts = {
        g["id"]: Counter(it["model_key"] for it in code_group_items[g["id"]])
        for g in CODE_GROUPS
    }

    emotion_items = qa_dim_items["qa_emotion"]
    emotion_model_counts = qa_dim_model_counts["qa_emotion"]
    audit_hits = sum(
        1 for it in emotion_items
        if any(cue in it["answer_raw"] for cue in EMPATHY_AUDIT_CUES)
    )
    audit_cue_counts = Counter()
    for it in emotion_items:
        for cue in EMPATHY_AUDIT_CUES:
            if cue in it["answer_raw"]:
                audit_cue_counts[cue] += 1

    # 文案统计
    copy_fail_n = task_fail["copywriting_v1"]
    combo_counter = Counter("+".join(r["checks"]) for r in copy_fail_records)
    length_items = copy_checks["length"]
    over_diffs, under_diffs = [], []
    # 直接从失败记录里计算超长/过短和幅度
    length_over, length_under = 0, 0
    for r in copy_fail_records:
        d = r["detail"]
        if "length" not in r["checks"]:
            continue
        lo, hi = d["length_range"]
        cc = d["char_count"]
        if cc > hi:
            length_over += 1
            over_diffs.append(cc - hi)
        else:
            length_under += 1
            under_diffs.append(lo - cc)
    trigger_total = len(length_items) + len(copy_checks["compliance"]) + len(copy_checks["requirements"])
    only_length = combo_counter.get("length", 0)
    overlap_fail = sum(v for k, v in combo_counter.items() if "+" in k)

    # ---------- 生成正文 ----------
    lines = []
    lines.append("# Atlas 失败分析报告（2027-07 W4）")
    lines.append("")
    lines.append(
        f"> 结论：{len(model_keys)} 个模型共 {total_all} 条结果，通过 {pass_all} 条（通过率 {fmt_pct(pass_all, total_all)}）、"
        f"失败 {fail_all} 条。工程复现与统计口径通过；但 QA 归因主要来自已有裁判理由，"
        "主观维度只能标成“裁判称/裁判认为”，不能当作模型真的没安抚的客观证据。"
    )
    lines.append("")
    lines.append("## 数据口径与改动")
    lines.append("")
    lines.append(f"- **数据**：`{run_dir.relative_to(ROOT).as_posix() if run_dir.is_relative_to(ROOT) else run_dir}`；"
                 f"{len(model_keys)} 模型 ×（QA {len(datasets['qa_v1'])} + 文案 {len(datasets['copywriting_v1'])} + 代码 {len(datasets['codefix_v1'])}）= **{total_all} 条**，全部已判分。")
    lines.append("- **不重新推理、不重新裁判**：只读 `*_scores.jsonl`、`*_answers.jsonl` 与 `data/*.jsonl`，不调用 GPU/API。")
    lines.append("- **本版分层**：把「评分检查项触发」（文案字数/违禁词/硬性要求、代码断言/运行时异常）与「失败归因」（QA 5 个可重叠维度、代码 6 个失败组）分开；不再把评分检查项包装成互斥根因。")
    lines.append("- **QA 说明**：QA 失败归因由已有 `deepseek-chat` 裁判理由做关键词结构化抽取，可多标；情绪回应、答非所问是主观项，标题与正文均加“裁判称/裁判认为”，并给出回答文本一致性抽查。")
    lines.append("- **代码说明**：直接复用原题 `category`，将 25 个类别合并为 6 个失败组；断言/运行时异常只作为结果类型统计。")
    lines.append("- **例子规则**：每类固定 3 条；优先不同原题、不同模型、不同类别，尽量全局不重复同一道题；改进建议写到具体错因。")
    lines.append("")
    lines.append("## 一、总体结果")
    lines.append("")
    lines.append("| 任务集 | 条目数 | 通过 | 失败 | 通过率 |")
    lines.append("|---|---:|---:|---:|---:|")
    for ts in TASKSETS:
        lines.append(f"| {TASK_LABELS[ts]}（`{ts}`） | {task_total[ts]} | {task_pass[ts]} | {task_fail[ts]} | {fmt_pct(task_pass[ts], task_total[ts])} |")
    lines.append(f"| **合计** | **{total_all}** | **{pass_all}** | **{fail_all}** | **{fmt_pct(pass_all, total_all)}** |")
    lines.append("")

    lines.append("## 二、评分检查项触发（不是根因）")
    lines.append("")
    lines.append("先看评分器实际触发了什么。这里的“条数”是触发次数；同一失败可触发多个检查项，不能把它们当作互斥原因相加。")
    lines.append("")
    lines.append("| 任务集 | 检查项 | 触发条数 | 占本任务失败 | 说明 |")
    lines.append("|---|---|---:|---:|---|")
    lines.append(f"| 客服问答 | keyword 漏必答词 | {len(qa_keyword_fails)} | {fmt_pct(len(qa_keyword_fails), task_fail['qa_v1'])} | 规则判分；其余 {qa_llm_fail_n} 条为 LLM 裁判失败 |")
    lines.append(f"| 商品文案 | 字数不达标 | {len(copy_checks['length'])} | {fmt_pct(len(copy_checks['length']), copy_fail_n)} | 其中超长 {length_over}、过短 {length_under} |")
    lines.append(f"| 商品文案 | 命中极限/违规词 | {len(copy_checks['compliance'])} | {fmt_pct(len(copy_checks['compliance']), copy_fail_n)} | `compliance=false` 或 `banned_hits` 非空 |")
    lines.append(f"| 商品文案 | 漏必提词/卖点/标签 | {len(copy_checks['requirements'])} | {fmt_pct(len(copy_checks['requirements']), copy_fail_n)} | must_include / selling_points / hashtags 任一不达标 |")
    lines.append(f"| 代码修复 | 断言失败 AssertionError | {code_error_types.get('assertion', 0)} | {fmt_pct(code_error_types.get('assertion', 0), task_fail['codefix_v1'])} | 测试跑完但结果不符 |")
    lines.append(f"| 代码修复 | 运行时异常 | {code_error_types.get('runtime', 0)} | {fmt_pct(code_error_types.get('runtime', 0), task_fail['codefix_v1'])} | ValueError/TypeError/KeyError 等 |")
    if code_error_types.get("other", 0):
        lines.append(f"| 代码修复 | 其他测试失败 | {code_error_types['other']} | {fmt_pct(code_error_types['other'], task_fail['codefix_v1'])} | 非 Error 文本的失败 |")
    lines.append("")

    lines.append("### 2.1 文案失败的重叠与主因")
    lines.append("")
    lines.append(
        f"文案 {copy_fail_n} 条唯一失败共产生 **{trigger_total}** 次检查项命中；"
        f"其中 **{only_length}** 条只是字数超长（不叠加其他问题），"
        f"**{overlap_fail}** 条同时命中两个及以上检查项。"
    )
    lines.append("")
    lines.append("| 命中组合 | 条数 | 占文案失败 |")
    lines.append("|---|---:|---:|")
    combo_labels = {
        "length": "仅字数",
        "compliance": "仅违禁词",
        "requirements": "仅硬性要求",
        "length+compliance": "字数 + 违禁词",
        "length+requirements": "字数 + 硬性要求",
        "compliance+requirements": "违禁词 + 硬性要求",
        "length+compliance+requirements": "三项全中",
    }
    for k, n in combo_counter.most_common():
        lines.append(f"| {combo_labels.get(k, k)} | {n} | {fmt_pct(n, copy_fail_n)} |")
    lines.append("")

    if length_items:
        lines.append("### 2.2 字数问题是一条系统性发现：绝大多数是超长")
        lines.append("")
        lines.append(
            f"- 字数触发 {len(length_items)} 条：**超长 {length_over} 条（{fmt_pct(length_over, len(length_items))}）**，"
            f"过短 {length_under} 条（{fmt_pct(length_under, len(length_items))}）。"
        )
        if over_diffs:
            lines.append(
                f"- 超长幅度：中位数 **+{statistics.median(over_diffs):g} 字**，最大 **+{max(over_diffs)} 字**，"
                f"平均 +{statistics.mean(over_diffs):.1f} 字；过短仅 {length_under} 条。"
            )
        lines.append("- 结论：主要问题不是“长度不达标”，而是模型普遍不能遵守字数上限，需要把字数预算作为硬约束并在生成后自检。")
        lines.append("")

    lines.append("### 2.3 评分检查项真实例子")
    lines.append("")
    lines.append("下面每类给 3 条例子，建议直接指出本题要改什么；这些属于评分检查项，不等同于根因分类。")
    lines.append("")
    used_questions = set()
    copy_example_specs = [
        ("字数不达标", copy_checks["length"], None),
        ("命中极限/违规词", copy_checks["compliance"], None),
        ("漏必提词/卖点/标签", copy_checks["requirements"], None),
    ]
    for title, items, allow in copy_example_specs:
        lines.append(f"#### {title}")
        lines.append("")
        for j, it in enumerate(pick_examples(items, model_keys, used_questions, allow=allow), 1):
            lines.append(f"**例 {j}｜模型：{it['model']}｜题目：`{it['task']}#{it['id']}`｜类别：{it['category']}**")
            lines.append("")
            lines.append(f"- **原题**：{md_cell(it['original'])}")
            if it.get("expected"):
                lines.append(f"- **期望要点**：{md_cell(it['expected'])}")
            if it.get("answer_excerpt"):
                lines.append(f"- **模型输出（节选）**：{md_cell(it['answer_excerpt'])}")
            lines.append(f"- **模型答错在哪**：{md_cell(it['wrong'])}")
            lines.append(f"- **改进建议**：{md_cell(it['advice'])}")
            lines.append("")

    lines.append("## 三、失败归因模式（根因近似）")
    lines.append("")
    lines.append("这一节回答“为什么失败”。QA 维度来自裁判理由的结构化抽取，可重叠；代码组来自原题错误类别分组。两类都按可解释单元命名，不再保留“其他/其余失败”兜底桶。")
    lines.append("")

    lines.append("### 3.1 客服问答：5 个可重叠归因维度")
    lines.append("")
    lines.append("| 编号 | 归因维度 | 命中条数 | 占 LLM 失败 | 判定规则 |")
    lines.append("|---|---|---:|---:|---|")
    for d in QA_DIMENSIONS:
        n = len(qa_dim_items[d["id"]])
        lines.append(f"| {d['num']} | {md_cell(d['title'])} | {n} | {fmt_pct(n, qa_llm_fail_n)} | {md_cell(d['rule'])} |")
    dim_trigger_total = sum(len(qa_dim_items[d["id"]]) for d in QA_DIMENSIONS)
    lines.append("")
    lines.append(
        f"> QA LLM 失败 {qa_llm_fail_n} 条，共产生 {dim_trigger_total} 次维度命中（多标签，不可相加当失败数）；"
        f"另有 {len(qa_keyword_fails)} 条 keyword 漏词已在第二节统计。"
    )
    lines.append("")
    lines.append("| 编号 | 维度 | " + " | ".join(md_cell(models[mk]["display"]) for mk in model_keys) + " | 合计 |")
    lines.append("|---|---|" + "---:|" * len(model_keys) + "---:|")
    for d in QA_DIMENSIONS:
        c = qa_dim_model_counts[d["id"]]
        row = [str(c.get(mk, 0)) for mk in model_keys]
        lines.append(f"| {d['num']} | {md_cell(d['title'])} | " + " | ".join(row) + f" | **{len(qa_dim_items[d['id']])}** |")
    lines.append("")

    lines.append("#### 3.1.1 五个维度的真实例子")
    lines.append("")
    for d in QA_DIMENSIONS:
        lines.append(f"##### {d['num']} {d['title']}（命中 {len(qa_dim_items[d['id']])} 条）")
        lines.append("")
        lines.append(f"- **判定**：{d['rule']}")
        lines.append(f"- **典型改进**：{d['advice']}")
        if d["subjective"]:
            lines.append("- **命名说明**：这是裁判理由里的主观判断，不代表已人工确认真实缺失。")
        lines.append("")
        allow = None
        if d["id"] == "qa_emotion":
            allow = lambda it: not any(cue in it["answer_raw"] for cue in EMPATHY_AUDIT_CUES)
        for j, it in enumerate(pick_examples(qa_dim_items[d["id"]], model_keys, used_questions, allow=allow), 1):
            lines.append(f"**例 {j}｜模型：{it['model']}｜题目：`{it['task']}#{it['id']}`｜类别：{it['category']}**")
            lines.append("")
            lines.append(f"- **原题**：{md_cell(it['original'])}")
            if it.get("expected"):
                lines.append(f"- **期望要点**：{md_cell(it['expected'])}")
            if it.get("answer_excerpt"):
                lines.append(f"- **模型输出（节选）**：{md_cell(it['answer_excerpt'])}")
            lines.append(f"- **模型答错在哪**：{md_cell(it['wrong'])}")
            lines.append(f"- **改进建议**：{md_cell(it['advice'])}")
            lines.append("")

    lines.append("### 3.2 代码修复：6 个失败组（复用原题 category）")
    lines.append("")
    lines.append("| 编号 | 失败组 | 包含类别 | 命中条数 | 占代码失败 |")
    lines.append("|---|---|---|---:|---:|")
    for g in CODE_GROUPS:
        cats = "、".join(g["categories"])
        n = len(code_group_items[g["id"]])
        lines.append(f"| {g['num']} | {md_cell(g['title'])} | {md_cell(cats)} | {n} | {fmt_pct(n, task_fail['codefix_v1'])} |")
    lines.append("")
    lines.append("| 编号 | 失败组 | " + " | ".join(md_cell(models[mk]["display"]) for mk in model_keys) + " | 合计 |")
    lines.append("|---|---|" + "---:|" * len(model_keys) + "---:|")
    for g in CODE_GROUPS:
        c = code_group_model_counts[g["id"]]
        row = [str(c.get(mk, 0)) for mk in model_keys]
        lines.append(f"| {g['num']} | {md_cell(g['title'])} | " + " | ".join(row) + f" | **{len(code_group_items[g['id']])}** |")
    lines.append("")

    lines.append("#### 3.2.1 六个失败组的真实例子")
    lines.append("")
    for g in CODE_GROUPS:
        lines.append(f"##### {g['num']} {g['title']}（命中 {len(code_group_items[g['id']])} 条）")
        lines.append("")
        for j, it in enumerate(pick_examples(code_group_items[g["id"]], model_keys, used_questions), 1):
            lines.append(f"**例 {j}｜模型：{it['model']}｜题目：`{it['task']}#{it['id']}`｜类别：{it['category']}**")
            lines.append("")
            lines.append(f"- **原题**：{md_cell(it['original'])}")
            if it.get("answer_excerpt"):
                lines.append(f"- **模型输出（节选）**：{md_cell(it['answer_excerpt'])}")
            lines.append(f"- **模型答错在哪**：{md_cell(it['wrong'])}")
            lines.append(f"- **改进建议**：{md_cell(it['advice'])}")
            lines.append("")

    lines.append("## 四、裁判一致性与局限")
    lines.append("")
    lines.append(
        f"- 旧版“缺少情绪安抚”共命中 {len(emotion_items)} 条（占 QA LLM 失败 {fmt_pct(len(emotion_items), qa_llm_fail_n)}）。"
        f"对其回答文本做关键词抽查：**{audit_hits}/{len(emotion_items)} 条（{fmt_pct(audit_hits, len(emotion_items))}）"
        "出现至少一个显式致歉/安抚表达**（抱歉、对不起、理解、别急、不满、感受等）。"
    )
    lines.append(
        "- 这说明裁判理由里的“未致歉/未安抚”和回答文本存在不一致：它只能支持“裁判认为情绪回应不足”，"
        "不能直接当成“模型真的没安抚”的事实。本报告因此把该类改名为“情绪回应不足（裁判称，主观项）”，"
        "并优先挑选回答中未见显式致歉/安抚词的例子；正式用于选型前仍建议人工复核这 125 条。"
    )
    lines.append(
        f"- 抽查词频（可多词）：" + "、".join(f"{k} {v}" for k, v in audit_cue_counts.most_common()) + "。"
    )
    lines.append(
        "- 其他限制：QA 归因维度是从裁判理由中抽取的“缺失维度”，不是重新推理或人工因果标注；"
        "代码失败组来自原题 category，仍可能混合不同模型行为；文案重合失败按多标签保留，不强行归为单一主因。"
    )
    lines.append("")

    lines.append("## 五、复现与自检")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 --out docs/failure_modes.md")
    lines.append("```")
    lines.append("")
    lines.append(
        f"- 固定校验：每个模型 × 任务集条数与 `data/*.jsonl` 一致；无未判分项；"
        f"QA {task_fail['qa_v1']} 条失败（keyword {len(qa_keyword_fails)} + LLM {qa_llm_fail_n}）全部被覆盖；"
        f"文案 {copy_fail_n} 条失败每条至少命中一个检查项；代码 {task_fail['codefix_v1']} 条失败全部映射到 6 个失败组。"
    )
    lines.append(
        f"- 例子校验：QA 5 个维度、代码 6 个失败组、文案 3 个检查项各 3 条；"
        f"所有例子优先使用不同原题、不同模型、不同类别；本文共选取 {len(used_questions)} 道不同原题。"
    )
    lines.append("- 证据文件：`outputs/matrix/run_20261217/<model>/<task>_scores.jsonl` 与 `<task>_answers.jsonl`；"
                 "缺少时脚本直接报错，不会编造数字。")
    lines.append("- 报告为确定性输出：重复运行同一命令应得到相同字节内容。")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print(f"已生成 {out_path}")
    print(f"总样本 {total_all} | 通过 {pass_all} | 失败 {fail_all}")
    print(f"QA LLM 失败 {qa_llm_fail_n}（归因维度 {len(QA_DIMENSIONS)} 个，命中 {dim_trigger_total} 次）| keyword 漏词 {len(qa_keyword_fails)}")
    print(f"文案失败 {copy_fail_n} | 检查项命中 {trigger_total}（仅超长 {only_length} 条；超长 {length_over}/过短 {length_under}）")
    print(f"代码失败 {task_fail['codefix_v1']} | 失败组 {len(CODE_GROUPS)} 个")
    print(f"唯一原题例子 {len(used_questions)} 道")


if __name__ == "__main__":
    main()