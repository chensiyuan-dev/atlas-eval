#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Atlas 失败聚类分析（2027-07 W4）。

只读取已有矩阵运行结果（*_scores.jsonl / *_answers.jsonl）和任务集原题，
按确定性规则聚出失败模式，生成 docs/failure_modes.md；不重新跑推理，不调用 API。

用法（仓库根目录）：
  python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 \
      --out docs/failure_modes.md
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKSETS = ("qa_v1", "copywriting_v1", "codefix_v1")
TASK_LABELS = {
    "qa_v1": "客服问答",
    "copywriting_v1": "商品文案",
    "codefix_v1": "代码修复",
}

# 模型展示顺序：API 对照 → 本地最强 → 本地中档 → 本地更小。未列出的模型按名字排在后面。
MODEL_PRIORITY = [
    "deepseek-chat",
    "qwen25-7b-awq",
    "qwen25-3b-awq",
    "qwen25-15b-awq",
    "qwen25-05b",
]

MIN_EXAMPLES = 3
MAX_ANSWER_EXCERPT = 160

# QA 的 LLM 裁判理由分类线索（按优先级匹配，互斥）。
QA_EMPATHY_CUES = ("安抚", "共情", "致歉", "道歉", "情绪")
QA_GENERIC_CUES = (
    "泛泛",
    "仅给建议",
    "仅解释",
    "仅罗列",
    "未针对",
    "答非所问",
    "误解",
    "未正面回应",
    "推诿",
    "自行",
    "断言",
    "仅泛",
)

MODES = [
    {
        "id": "qa_no_empathy",
        "num": "M1",
        "task": "qa_v1",
        "title": "客服回答缺少情绪安抚",
        "rule": "LLM 裁判理由含「安抚/共情/致歉/道歉/情绪」",
        "advice": "先回应情绪（致歉/安抚），再给核实与处理动作；不要把“仅建议用户自行处理”当成安抚。",
    },
    {
        "id": "qa_generic",
        "num": "M2",
        "task": "qa_v1",
        "title": "客服回答泛泛而谈或答非所问",
        "rule": "LLM 裁判理由含「泛泛/仅给建议/仅解释/仅罗列/未针对/答非所问/误解/未正面回应/推诿/自行/断言/仅泛」",
        "advice": "先复述用户的具体诉求，再给针对性的处理动作；不要只解释可能原因或让用户自行处理。",
    },
    {
        "id": "qa_missing_action",
        "num": "M3",
        "task": "qa_v1",
        "title": "客服缺少核实、承诺或处理动作",
        "rule": "其余 LLM 裁判失败（典型为未核实、未承诺、未联系、未提供方案等）",
        "advice": "回答里显式承诺一个具体动作（如核实订单/联系快递/升级专员/补发退款）并给出下一步或时限。",
    },
    {
        "id": "qa_keyword_missing",
        "num": "M4",
        "task": "qa_v1",
        "title": "客服规则题漏掉必答关键词",
        "rule": "keyword 规则题判 0 且 `detail.missing` 非空",
        "advice": "按期望要点逐项检查必答关键词，把缺失信息明确写进回答后再提交。",
    },
    {
        "id": "copy_length",
        "num": "M5",
        "task": "copywriting_v1",
        "title": "商品文案字数超出或低于限制",
        "rule": "`detail.checks.length == false`",
        "advice": "先列 3 个卖点骨架再扩写；输出前按题面「不含空白、含标点」的口径数字数，压到规定区间内。",
    },
    {
        "id": "copy_compliance",
        "num": "M6",
        "task": "copywriting_v1",
        "title": "商品文案命中极限词或违规功效词",
        "rule": "`detail.checks.compliance == false` 或 `detail.banned_hits` 非空",
        "advice": "删除或替换广告法极限词/虚假功效词，改成可验证的平实表述（如把“最佳”改成具体卖点）。",
    },
    {
        "id": "copy_requirements",
        "num": "M7",
        "task": "copywriting_v1",
        "title": "商品文案漏必提词、卖点或标签",
        "rule": "`must_include` / `selling_points` / `hashtags` 任一为 false",
        "advice": "生成前把必提词、卖点数量和标签数量写成检查清单；输出后先自检硬性项，再做语言润色。",
    },
    {
        "id": "code_assertion",
        "num": "M8",
        "task": "codefix_v1",
        "title": "代码修复逻辑或边界断言失败",
        "rule": "`detail.error` 含 `AssertionError`",
        "advice": "对照失败的测试断言写最小复现用例，检查边界条件、初始化位置与返回值；修复后在题面 tests 上本地回归。",
    },
    {
        "id": "code_runtime",
        "num": "M9",
        "task": "codefix_v1",
        "title": "代码修复运行时异常",
        "rule": "`detail.error` 含 AssertionError 之外的 Error（ValueError/TypeError/AttributeError 等）",
        "advice": "针对该异常补空值、类型转换或除零保护，并用题面 tests 回归验证。",
    },
    {
        "id": "code_other",
        "num": "M10",
        "task": "codefix_v1",
        "title": "代码修复其他测试失败",
        "rule": "`detail.error` 不含 Error 字样或 error 为空",
        "advice": "先复现判分器原始报错，再按报错类型修复。",
    },
]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(text, limit=None):
    """把模型输出/原题压成单行；过长时截断并加省略号。"""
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


def pick_examples(items, model_keys, limit=MIN_EXAMPLES):
    """确定性选出 3 条例子：优先不同模型各取 1 条，按固定模型优先级；不足再补齐。"""
    order = {key: i for i, key in enumerate(model_keys)}
    ordered = sorted(items, key=lambda it: (order.get(it["model_key"], 10**6), it["id"]))
    picked = []
    seen_models = set()
    for it in ordered:
        if it["model_key"] not in seen_models:
            picked.append(it)
            seen_models.add(it["model_key"])
            if len(picked) == limit:
                return picked
    picked_ids = {(it["model_key"], it["id"]) for it in picked}
    for it in ordered:
        key = (it["model_key"], it["id"])
        if key in picked_ids:
            continue
        picked.append(it)
        picked_ids.add(key)
        if len(picked) == limit:
            break
    return picked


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
    }


def main():
    ap = argparse.ArgumentParser(description="Atlas 失败聚类：读取已有运行结果生成 docs/failure_modes.md")
    ap.add_argument("--run-dir", default="outputs/matrix/run_20261217")
    ap.add_argument("--out", default="docs/failure_modes.md")
    args = ap.parse_args()

    run_dir = resolve_path(args.run_dir)
    out_path = resolve_path(args.out)
    if not run_dir.is_dir():
        raise SystemExit(f"找不到运行结果目录：{run_dir}")

    # 任务集原题
    datasets = {}
    for ts in TASKSETS:
        p = ROOT / "data" / f"{ts}.jsonl"
        require_file(p, "任务集文件")
        rows = load_jsonl(p)
        datasets[ts] = {row["id"]: row for row in rows}
        if len(datasets[ts]) != len(rows):
            raise SystemExit(f"任务集 {ts} 存在重复 id")

    # 模型目录与展示名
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

    entries = defaultdict(list)
    task_total = Counter()
    task_pass = Counter()
    task_fail = Counter()

    for mk in model_keys:
        display = models[mk]["display"]
        mdir = models[mk]["dir"]
        for ts in TASKSETS:
            scores_path = require_file(mdir / f"{ts}_scores.jsonl", "评分明细")
            answers_path = require_file(mdir / f"{ts}_answers.jsonl", "模型输出")
            scores = load_jsonl(scores_path)
            answers = load_jsonl(answers_path)
            ds = datasets[ts]

            # 口径校验：条数、id 集合、无未判分项
            if len(scores) != len(ds):
                raise SystemExit(f"{mk}/{ts}: scores 条数 {len(scores)} != 任务集 {len(ds)}")
            score_ids = {r.get("id") for r in scores}
            if score_ids != set(ds):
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
                ans = ans_by_id.get(item_id, {})
                category = data.get("category") or sc.get("category")

                if ts == "qa_v1":
                    detail = sc.get("detail") or {}
                    judge = sc.get("judge")
                    reason = norm(detail.get("reason", ""))
                    original = norm(data.get("input", ""))
                    expected = norm(data.get("expected", ""))
                    if judge == "keyword":
                        missing = detail.get("missing") or []
                        missing_txt = "、".join(str(x) for x in missing) or "（未列出）"
                        mode_id = "qa_keyword_missing"
                        wrong = f"keyword 规则判分缺失关键词：{missing_txt}"
                        advice = f"对照期望要点补齐缺失关键词：{missing_txt}。"
                    else:
                        if any(cue in reason for cue in QA_EMPATHY_CUES):
                            mode_id = "qa_no_empathy"
                        elif any(cue in reason for cue in QA_GENERIC_CUES):
                            mode_id = "qa_generic"
                        else:
                            mode_id = "qa_missing_action"
                        if not reason:
                            reason = "（裁判未给出 reason，请查看 detail 原文）"
                        wrong = f"LLM 裁判判 0：{reason}"
                        advice = next(m["advice"] for m in MODES if m["id"] == mode_id)
                    entries[mode_id].append(make_item(
                        mode_id, ts, mk, display, item_id, category,
                        original, wrong, advice,
                        expected=expected, answer=ans.get("output", ""),
                    ))

                elif ts == "copywriting_v1":
                    detail = sc.get("detail") or {}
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

                    if not checks.get("length", True):
                        mode_id = "copy_length"
                        direction = "超出上限" if (isinstance(char_count, int) and isinstance(hi, int) and char_count > hi) else "低于下限"
                        wrong = f"字数 {char_count}，要求 {lo}-{hi}（{direction}；checks.length=false）"
                        advice = (
                            f"先列卖点骨架再扩写，输出前按题面口径数字数；"
                            f"本题需调整到 {lo}-{hi} 字（当前 {char_count} 字，{direction}）。"
                        )
                        entries[mode_id].append(make_item(
                            mode_id, ts, mk, display, item_id, category,
                            original, wrong, advice,
                            expected=expected, answer=ans.get("output", ""),
                        ))

                    if (not checks.get("compliance", True)) or banned:
                        mode_id = "copy_compliance"
                        hits = "、".join(str(x) for x in banned) or "（banned_hits 为空，仅 compliance=false）"
                        wrong = (
                            f"命中禁用/极限词：{hits}；"
                            f"checks.compliance={'true' if checks.get('compliance') else 'false'}"
                        )
                        advice = (
                            f"删除或替换违规/极限词（本题命中：{hits}），"
                            "改用可验证的平实卖点表述。"
                        )
                        entries[mode_id].append(make_item(
                            mode_id, ts, mk, display, item_id, category,
                            original, wrong, advice,
                            expected=expected, answer=ans.get("output", ""),
                        ))

                    req_bad = []
                    if not checks.get("must_include", True):
                        missing = detail.get("must_include_missing") or []
                        req_bad.append(f"缺必提词「{'、'.join(missing) or '见 checks.must_include'}」")
                    if not checks.get("selling_points", True):
                        missing_idx = detail.get("missing_selling_point_index") or []
                        req_bad.append(
                            f"卖点覆盖 {detail.get('matched_selling_points')}/{len(data.get('selling_point_checks') or [])} "
                            f"（要求至少 {detail.get('min_selling_points')}；未覆盖卖点索引 {missing_idx}）"
                        )
                    if not checks.get("hashtags", True):
                        req_bad.append(
                            f"话题标签 {detail.get('hashtag_count')} 个（要求至少 {detail.get('hashtag_min')} 个）"
                        )
                    if req_bad:
                        mode_id = "copy_requirements"
                        check_txt = "，".join(
                            f"{k}={'true' if checks.get(k) else 'false'}"
                            for k in ("must_include", "selling_points", "hashtags")
                        )
                        wrong = "；".join(req_bad) + f"；checks: {check_txt}"
                        advice = next(m["advice"] for m in MODES if m["id"] == mode_id)
                        entries[mode_id].append(make_item(
                            mode_id, ts, mk, display, item_id, category,
                            original, wrong, advice,
                            expected=expected, answer=ans.get("output", ""),
                        ))

                else:  # codefix_v1
                    detail = sc.get("detail") or {}
                    err = norm(detail.get("error", ""), 240)
                    original = (
                        f"修复 {data.get('language', 'python')} 函数 "
                        f"`{data.get('entrypoint', '')}`：{data.get('title', '')}；"
                        f"坏代码：{norm(data.get('buggy_code', ''), 180)}；"
                        f"题面测试报错：{norm(data.get('error', ''), 180)}"
                    )
                    if "AssertionError" in err:
                        mode_id = "code_assertion"
                        wrong = f"测试断言失败：{err}"
                        advice = next(m["advice"] for m in MODES if m["id"] == mode_id)
                    elif "Error" in err:
                        mode_id = "code_runtime"
                        wrong = f"运行时报错：{err}"
                        advice = next(m["advice"] for m in MODES if m["id"] == mode_id)
                    else:
                        mode_id = "code_other"
                        wrong = f"测试失败：{err or '（detail.error 为空）'}"
                        advice = next(m["advice"] for m in MODES if m["id"] == mode_id)
                    entries[mode_id].append(make_item(
                        mode_id, ts, mk, display, item_id, category,
                        original, wrong, advice,
                        answer=ans.get("output", ""),
                    ))

    # 只输出样本量 >= MIN_EXAMPLES 的模式；但覆盖校验用全部模式。
    active_modes = [(m, entries.get(m["id"], [])) for m in MODES]
    skipped = [(m, items) for m, items in active_modes if len(items) < MIN_EXAMPLES]
    active_modes = [(m, items) for m, items in active_modes if len(items) >= MIN_EXAMPLES]
    if len(active_modes) < 5:
        raise SystemExit(f"有效失败模式只有 {len(active_modes)} 类（要求 ≥5），请检查数据与规则")

    # 覆盖校验：每个任务集的失败条目必须全被至少一个模式覆盖。
    for ts in TASKSETS:
        union = set()
        for m in MODES:
            if m["task"] != ts:
                continue
            for it in entries.get(m["id"], []):
                union.add((it["model_key"], it["id"]))
        if len(union) != task_fail[ts]:
            missing = task_fail[ts] - len(union)
            raise SystemExit(f"覆盖校验失败：{ts} 失败 {task_fail[ts]} 条，聚类覆盖 {len(union)} 条，漏 {missing} 条")

    total_all = sum(task_total.values())
    pass_all = sum(task_pass.values())
    fail_all = sum(task_fail.values())

    mode_counts = {m["id"]: len(entries.get(m["id"], [])) for m in MODES}
    mode_model_counts = {}
    for m in MODES:
        c = Counter(it["model_key"] for it in entries.get(m["id"], []))
        mode_model_counts[m["id"]] = c

    lines = []
    lines.append("# Atlas 失败聚类分析（2027-07 W4）")
    lines.append("")
    lines.append(
        f"> 结论：{len(model_keys)} 个模型共 {total_all} 条已判分结果，失败 {fail_all} 条（通过率 {fmt_pct(pass_all, total_all)}）。"
        f"按确定性规则聚成 **{len(active_modes)} 类失败模式**，每类至少 {MIN_EXAMPLES} 条真实例子；"
        "本文所有数字和例子都由 `scripts/cluster_failures.py` 从已有结果文件生成，可重跑核对。"
    )
    lines.append("")
    lines.append("## 数据口径")
    lines.append("")
    lines.append(f"- **数据来源**：`{run_dir.relative_to(ROOT).as_posix() if run_dir.is_relative_to(ROOT) else run_dir}`（已有矩阵运行结果；不重新推理、不调用 API）。")
    lines.append(
        f"- **样本**：{len(model_keys)} 个模型 × "
        f"（QA {len(datasets['qa_v1'])} 条 + 文案 {len(datasets['copywriting_v1'])} 条 + 代码修复 {len(datasets['codefix_v1'])} 条）"
        f" = **{total_all} 条**，全部已在 `*_scores.jsonl` 中判分（score ∈ {{0,1}}，无未判分项）。"
    )
    lines.append("- **模型**：" + "；".join(f"{mk}（{models[mk]['display']}）" for mk in model_keys) + "。")
    lines.append(
        "- **聚类方法**：规则聚类，直接读取已有 `*_scores.jsonl` 的判分详情——"
        "QA 用 `detail.reason` / `detail.missing`，文案用 `detail.checks` / `banned_hits` / `char_count`，"
        "代码修复用 `detail.error`。规则全部写死在 `scripts/cluster_failures.py`，重复运行结果一致。"
    )
    lines.append(
        "- **口径注意**：文案三类可重叠（如一条文案既超长又命中极限词），所以文案各模式命中数相加会大于文案失败总数；"
        "QA 按「keyword → 情绪 → 泛泛/答非所问 → 处理动作缺失」优先级互斥归类；代码按断言/运行时异常互斥归类。"
    )
    lines.append("")

    lines.append("## 一、总体结果")
    lines.append("")
    lines.append("| 任务集 | 条目数 | 通过 | 失败 | 通过率 |")
    lines.append("|---|---:|---:|---:|---:|")
    for ts in TASKSETS:
        lines.append(
            f"| {TASK_LABELS[ts]}（`{ts}`） | {task_total[ts]} | {task_pass[ts]} | {task_fail[ts]} | {fmt_pct(task_pass[ts], task_total[ts])} |"
        )
    lines.append(
        f"| **合计** | **{total_all}** | **{pass_all}** | **{fail_all}** | **{fmt_pct(pass_all, total_all)}** |"
    )
    lines.append("")

    lines.append("## 二、失败模式总览")
    lines.append("")
    lines.append("| 编号 | 任务集 | 失败模式 | 命中条数 | 占本任务失败比 | 判定规则 |")
    lines.append("|---|---|---|---:|---:|---|")
    for m, items in active_modes:
        ts = m["task"]
        lines.append(
            f"| {m['num']} | {TASK_LABELS[ts]} | {md_cell(m['title'])} | {len(items)} | "
            f"{fmt_pct(len(items), task_fail[ts])} | {md_cell(m['rule'])} |"
        )
    lines.append("")
    if skipped:
        lines.append(
            "> 以下规则命中不足 3 条，未写入详解："
            + "、".join(f"{m['num']} {m['title']}（{len(items)} 条）" for m, items in skipped)
            + "。"
        )
        lines.append("")

    lines.append("## 三、各失败模式的模型分布")
    lines.append("")
    lines.append("| 编号 | 模式 | " + " | ".join(md_cell(models[mk]["display"]) for mk in model_keys) + " | 合计 |")
    lines.append("|---|---|" + "---:|" * len(model_keys) + "---:|")
    for m, items in active_modes:
        c = mode_model_counts[m["id"]]
        row = [str(c.get(mk, 0)) for mk in model_keys]
        lines.append(
            f"| {m['num']} | {md_cell(m['title'])} | " + " | ".join(row) + f" | **{len(items)}** |"
        )
    lines.append("")

    lines.append("## 四、模式详解与真实例子")
    lines.append("")
    lines.append(
        "每条例子固定选 3 个不同模型的首条未过线样本（按固定模型优先级）；"
        "未截断的数字均可在对应 `*_scores.jsonl` 原文件查到。"
    )
    lines.append("")
    for m, items in active_modes:
        ts = m["task"]
        lines.append(f"### {m['num']} {m['title']}（命中 {len(items)} 条）")
        lines.append("")
        lines.append(f"- **任务集**：`{ts}`（{TASK_LABELS[ts]}）")
        lines.append(f"- **判定规则**：{m['rule']}")
        lines.append(f"- **典型改进**：{m['advice']}")
        lines.append("")
        for j, it in enumerate(pick_examples(items, model_keys), 1):
            lines.append(
                f"#### 例 {j}｜模型：{it['model']}｜题目：`{it['task']}#{it['id']}`｜类别：{it['category']}"
            )
            lines.append("")
            lines.append(f"- **原题**：{md_cell(it['original'])}")
            if it.get("expected"):
                lines.append(f"- **期望要点**：{md_cell(it['expected'])}")
            if it.get("answer_excerpt"):
                lines.append(f"- **模型输出（节选）**：{md_cell(it['answer_excerpt'])}")
            lines.append(f"- **模型答错在哪**：{md_cell(it['wrong'])}")
            lines.append(f"- **改进建议**：{md_cell(it['advice'])}")
            lines.append("")

    lines.append("## 五、复现与核验")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/cluster_failures.py --run-dir outputs/matrix/run_20261217 --out docs/failure_modes.md")
    lines.append("```")
    lines.append("")
    lines.append(
        f"- 脚本内置校验：每个模型 × 任务集条数与 `data/*.jsonl` 一致；没有未判分记录；"
        f"全部 {fail_all} 条失败记录均被至少一个模式覆盖；每个有效模式至少 {MIN_EXAMPLES} 条样本。"
    )
    lines.append(
        "- 证据文件：`outputs/matrix/run_20261217/<model>/<task>_scores.jsonl`（判分理由/错误）与 "
        "`<task>_answers.jsonl`（模型输出节选）；缺少这些文件时脚本会直接报错，不会编造数字。"
    )
    lines.append(
        "- QA 的失败理由来自已有 `deepseek-chat` 裁判记录，本文只做归类与举例，不重新裁判、不改变原判分。"
    )
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print(f"已生成 {out_path}")
    print(f"总样本 {total_all} | 通过 {pass_all} | 失败 {fail_all} | 有效模式 {len(active_modes)} 类")
    for m, items in active_modes:
        print(f"  {m['num']} {m['title']}: {len(items)} 条（占本任务失败 {fmt_pct(len(items), task_fail[m['task']])}）")


if __name__ == "__main__":
    main()