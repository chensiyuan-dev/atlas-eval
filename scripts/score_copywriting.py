# -*- coding: utf-8 -*-
"""第 2 套任务集「商品文案 v1」判分器（规则筛选 + 人工抽检留样）。

用法：
  校验任务集格式：
    python scripts/score_copywriting.py --check-dataset
  给模型输出打规则分（answers JSONL 每行含 id 与 output）：
    python scripts/score_copywriting.py --answers outputs/copy_answers.jsonl --out outputs/copy_scores.jsonl
  只做人工抽检抽签（按固定种子抽 10 条）：
    python scripts/score_copywriting.py --manual-sample 10

只用 Python 标准库。规则命中判定见 docs/copywriting_scoring.md。
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_TASKSET = os.path.join(ROOT, "data", "copywriting_v1.jsonl")
DEFAULT_SEED = 42

# 广告法极限词 / 虚假功效词（全局禁用；子串匹配，忽略大小写）
BANNED_WORDS = [
    "国家级", "世界级", "最高级", "最佳", "最强", "最优", "最低价", "最好",
    "第一", "唯一", "首个", "顶级", "顶尖", "终极", "极致", "绝对",
    "100%", "万能", "永久", "根治", "治疗", "治愈", "药到病除",
    "零风险", "零刺激", "纯天然", "无副作用", "无添加",
]

HASHTAG_RE = re.compile(r"#[^#\s]+")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def char_count(text):
    """正文有效字符数：去掉所有空白，保留标点与话题标签。"""
    return len(re.sub(r"\s+", "", text or ""))


def check_dataset(rows):
    """检查任务集自身是否符合设计约束，返回错误列表。"""
    errors = []
    if len(rows) != 100:
        errors.append(f"条数不是 100：{len(rows)}")
    ids = [r.get("id") for r in rows]
    if sorted(ids) != list(range(1, 101)):
        errors.append("id 不是 1..100 且不重复")
    required = [
        "id", "category", "product", "image_desc", "selling_points", "audience",
        "platform", "format", "tone", "length", "hashtag_min", "must_include",
        "selling_point_checks", "min_selling_points", "extra_banned",
        "input", "expected", "judge",
    ]
    for r in rows:
        i = r.get("id")
        for key in required:
            if key not in r:
                errors.append(f"id={i} 缺字段 {key}")
        if r.get("judge") != "rule+manual":
            errors.append(f"id={i} judge 应为 rule+manual")
        lr = r.get("length", [])
        if not (isinstance(lr, list) and len(lr) == 2 and 0 < lr[0] <= lr[1]):
            errors.append(f"id={i} length 非法：{lr}")
        if not isinstance(r.get("selling_points"), list) or len(r["selling_points"]) < 3:
            errors.append(f"id={i} selling_points 少于 3 个")
        checks = r.get("selling_point_checks", [])
        if not isinstance(checks, list) or len(checks) < 3 or any(not g for g in checks):
            errors.append(f"id={i} selling_point_checks 需至少 3 组且每组非空")
        if not (isinstance(r.get("min_selling_points"), int)
                and 0 < r["min_selling_points"] <= len(checks)):
            errors.append(f"id={i} min_selling_points 非法")
        if not r.get("must_include"):
            errors.append(f"id={i} must_include 为空")
    cats = Counter(r.get("category") for r in rows)
    if len(cats) != 10 or any(v != 10 for v in cats.values()):
        errors.append(f"类别不是 10 类各 10 条：{dict(cats)}")
    fmts = Counter(r.get("format") for r in rows)
    if len(fmts) != 5 or any(v != 20 for v in fmts.values()):
        errors.append(f"体裁不是 5 种各 20 条：{dict(fmts)}")
    return errors


def rule_score(row, output):
    """按规则判一条：全部通过得 1，否则 0。返回 (score, detail)。"""
    text = (output or "").strip()
    lower = text.lower()
    n_chars = char_count(text)
    min_len, max_len = row["length"]
    checks = {}

    checks["length"] = min_len <= n_chars <= max_len
    checks["must_include"] = all(term in text for term in row["must_include"])

    matched_points = []
    missing_points = []
    for idx, group in enumerate(row["selling_point_checks"]):
        if any(alt.lower() in lower for alt in group):
            matched_points.append(idx)
        else:
            missing_points.append(idx)
    checks["selling_points"] = len(matched_points) >= row["min_selling_points"]

    banned_hits = [w for w in BANNED_WORDS if w.lower() in lower]
    for w in row.get("extra_banned", []):
        if w and w.lower() in lower and w not in banned_hits:
            banned_hits.append(w)
    checks["compliance"] = not banned_hits

    hashtags = HASHTAG_RE.findall(text)
    checks["hashtags"] = len(hashtags) >= row.get("hashtag_min", 0)

    ok = all(checks.values())
    detail = {
        "char_count": n_chars,
        "length_range": row["length"],
        "must_include_missing": [t for t in row["must_include"] if t not in text],
        "matched_selling_points": len(matched_points),
        "min_selling_points": row["min_selling_points"],
        "missing_selling_point_index": missing_points,
        "banned_hits": banned_hits,
        "hashtag_count": len(hashtags),
        "hashtag_min": row.get("hashtag_min", 0),
        "checks": checks,
    }
    return (1 if ok else 0), detail


def manual_sample(rows, n, seed=DEFAULT_SEED):
    """固定种子抽 n 条，返回样本列表（用于人工抽检）。"""
    rng = random.Random(seed)
    picked = rng.sample(rows, min(n, len(rows)))
    return sorted(picked, key=lambda r: r["id"])


def main():
    ap = argparse.ArgumentParser(description="商品文案 v1 判分器（规则 + 人工抽检）")
    ap.add_argument("--taskset", default=DEFAULT_TASKSET)
    ap.add_argument("--answers", default=None, help="模型输出 JSONL（id + output）")
    ap.add_argument("--out", default=None, help="逐条得分 JSONL")
    ap.add_argument("--summary", default=None, help="汇总 JSON")
    ap.add_argument("--check-dataset", action="store_true", help="只校验任务集格式")
    ap.add_argument("--manual-sample", type=int, default=0, help="打印固定种子抽检的 id（默认抽 10%%）")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    rows = load_jsonl(args.taskset)

    if args.check_dataset:
        errs = check_dataset(rows)
        if errs:
            print("DATASET INVALID:")
            for e in errs:
                print(" -", e)
            sys.exit(1)
        print(f"DATASET OK: {len(rows)} items, 10 categories x 10, 5 formats x 20")
        if not args.answers:
            return

    if args.manual_sample:
        picked = manual_sample(rows, args.manual_sample, args.seed)
        print(f"manual sample ({args.manual_sample}, seed={args.seed}):")
        print(",".join(str(r["id"]) for r in picked))
        if not args.answers:
            return

    if not args.answers:
        print("需要 --answers，或使用 --check-dataset / --manual-sample")
        return

    answers = load_jsonl(args.answers)
    ans_by_id = {r["id"]: r.get("output", "") for r in answers}
    missing_ids = [r["id"] for r in rows if r["id"] not in ans_by_id]

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(args.answers)), "copy_scores.jsonl")
    sum_path = args.summary or (os.path.splitext(out_path)[0] + "_summary.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    results = []
    for r in rows:
        if r["id"] not in ans_by_id:
            results.append({
                "id": r["id"], "category": r["category"], "format": r["format"],
                "score": None, "status": "missing", "detail": {},
            })
            continue
        s, detail = rule_score(r, ans_by_id[r["id"]])
        results.append({
            "id": r["id"], "category": r["category"], "format": r["format"],
            "score": s, "status": "scored", "detail": detail,
        })

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    scored = [x for x in results if x["status"] == "scored"]
    passed = sum(x["score"] for x in scored)
    by_cat = defaultdict(list)
    by_fmt = defaultdict(list)
    for x in scored:
        by_cat[x["category"]].append(x["score"])
        by_fmt[x["format"]].append(x["score"])
    fail_reasons = Counter()
    for x in scored:
        if x["score"] == 0:
            for k, ok in x["detail"]["checks"].items():
                if not ok:
                    fail_reasons[k] += 1

    summary = {
        "taskset": os.path.abspath(args.taskset),
        "n_total": len(rows),
        "scored": len(scored),
        "missing": len(missing_ids),
        "accuracy_overall": round(passed / len(scored), 4) if scored else None,
        "accuracy_by_category": {k: round(sum(v) / len(v), 4) for k, v in by_cat.items()},
        "accuracy_by_format": {k: round(sum(v) / len(v), 4) for k, v in by_fmt.items()},
        "fail_reason_counts": dict(fail_reasons),
        "seed": args.seed,
        "manual_sample_ids": [r["id"] for r in manual_sample(rows, 10, args.seed)],
    }
    with open(sum_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("scores ->", out_path)
    print("summary ->", sum_path)


if __name__ == "__main__":
    main()