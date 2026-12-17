# -*- coding: utf-8 -*-
"""2027-02 W4：推荐逻辑 v0（预算 × 质量 × 延迟）。

输入：matrix_summary.json + configs/recommendation_v0.json
输出：recommendation.json + 控制台表格

规则：
  1. 对每个场景取 primary_taskset 的准确率作为质量；
  2. 先过滤：quality >= min_quality、cost_per_item <= 预算上限、avg_ms_per_item <= 延迟上限；
  3. 合格模型里按 strategy 选：cheapest（够用且最便宜）或 highest_quality（质量优先）；
  4. 若无模型同时通过三个门槛：输出“无模型达标”，并给出预算/延迟内质量最高者作为参考，明确标记未达质量阈值。
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_RULES = os.path.join(ROOT, "configs", "recommendation_v0.json")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt_pct(x):
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else "-"


def fmt_cost(x):
    return f"¥{x:.5f}" if isinstance(x, (int, float)) else "-"


def fmt_ms(x):
    return f"{x:.0f}ms" if isinstance(x, (int, float)) else "-"


def build_view(model_key, m, taskset):
    ts = m.get("tasksets", {}).get(taskset)
    if not ts:
        return None
    return {
        "model_key": model_key,
        "display_name": m.get("display_name", model_key),
        "taskset": taskset,
        "quality": ts.get("accuracy"),
        "cost_per_item_yuan": ts.get("cost_per_item_yuan"),
        "avg_ms_per_item": ts.get("avg_ms_per_item"),
        "infer_seconds": ts.get("infer_seconds"),
        "n_items": ts.get("n_items"),
        "provider": m.get("provider"),
        "quant": m.get("quant"),
        "family": m.get("family"),
    }


def choose(candidates, strategy):
    if strategy == "highest_quality":
        return sorted(candidates, key=lambda c: (-(c["quality"] or 0), c["cost_per_item_yuan"] or 0))[0]
    # cheapest：先保证够用，再选最便宜；同价选质量高
    return sorted(candidates, key=lambda c: (c["cost_per_item_yuan"] if c["cost_per_item_yuan"] is not None else 9e9,
                                             -(c["quality"] or 0)))[0]


def main():
    ap = argparse.ArgumentParser(description="Atlas 推荐逻辑 v0")
    ap.add_argument("--summary", default=None, help="默认 <run-dir>/matrix_summary.json")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--rules", default=DEFAULT_RULES)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.summary:
        summary_path = args.summary
    elif args.run_dir:
        summary_path = os.path.join(args.run_dir, "matrix_summary.json")
    else:
        print("需要 --summary 或 --run-dir")
        raise SystemExit(1)
    summary = load_json(summary_path)
    rules = load_json(args.rules)
    models = summary["models"]

    rec = {
        "version": rules.get("version", "recommend_v0"),
        "summary_path": os.path.abspath(summary_path),
        "note": rules.get("note", ""),
        "scenarios": {},
    }
    for key, sc in rules["scenarios"].items():
        views = []
        for mk, m in models.items():
            v = build_view(mk, m, sc["primary_taskset"])
            if v:
                views.append(v)
        # 各维度门槛检查
        budget = sc.get("max_cost_per_item_yuan")
        latency = sc.get("max_avg_latency_ms")
        min_q = sc.get("min_quality", 0.0)
        feasible_ql = [
            v for v in views
            if v["quality"] is not None
            and (budget is None or (v["cost_per_item_yuan"] is not None and v["cost_per_item_yuan"] <= budget))
            and (latency is None or (v["avg_ms_per_item"] is not None and v["avg_ms_per_item"] <= latency))
        ]
        passed = [v for v in feasible_ql if v["quality"] >= min_q]
        if passed:
            chosen = choose(passed, sc.get("strategy", "cheapest"))
            status = "ok"
            if len(passed) == 1:
                reason = (f"仅 1 个模型通过质量≥{min_q*100:.0f}%、单条成本≤{budget}、平均耗时≤{latency}ms 门槛，"
                          f"按 {sc.get('strategy')} 策略直接选中。")
            else:
                reason = (f"通过质量≥{min_q*100:.0f}%、单条成本≤{budget}、平均耗时≤{latency}ms 门槛，"
                          f"在 {len(passed)} 个合格模型中按 {sc.get('strategy')} 选出。")
        elif feasible_ql:
            chosen = choose(feasible_ql, "highest_quality")
            status = "below_quality_threshold"
            reason = (f"预算与延迟内无模型达到质量≥{min_q*100:.0f}%；给出该范围内质量最高的参考模型，"
                      f"但它不满足质量门槛，不建议直接上线。")
        else:
            chosen = choose(views, "highest_quality")
            status = "no_feasible_model"
            reason = "没有模型同时满足预算与延迟门槛；给出整体质量最高的参考模型，需放宽预算或降级需求。"
        rec["scenarios"][key] = {
            "title": sc["title"],
            "primary_taskset": sc["primary_taskset"],
            "thresholds": {"min_quality": min_q, "max_cost_per_item_yuan": budget, "max_avg_latency_ms": latency},
            "strategy": sc.get("strategy"),
            "status": status,
            "chosen": chosen,
            "reason": reason,
            "candidates": views,
        }

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(summary_path)), "recommendation.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)

    print("\n=== 推荐逻辑 v0：预算 × 质量 × 延迟 ===")
    for key, r in rec["scenarios"].items():
        c = r["chosen"]
        print(f"\n[{key}] {r['title']}（任务集 {r['primary_taskset']}）")
        print(f"门槛：质量≥{r['thresholds']['min_quality']*100:.0f}% | 单条成本≤{r['thresholds']['max_cost_per_item_yuan']}元 | 耗时≤{r['thresholds']['max_avg_latency_ms']}ms")
        print(f"结论（{r['status']}）：{c['display_name']} | 质量 {fmt_pct(c['quality'])} | 单条 {fmt_cost(c['cost_per_item_yuan'])} | 平均 {fmt_ms(c['avg_ms_per_item'])}")
        print(f"理由：{r['reason']}")
        print("候选：")
        for v in sorted(r["candidates"], key=lambda x: -(x["quality"] or 0)):
            flags = []
            if v["quality"] is not None and v["quality"] < r["thresholds"]["min_quality"]:
                flags.append("质量未达标")
            if r["thresholds"]["max_cost_per_item_yuan"] is not None and v["cost_per_item_yuan"] is not None and v["cost_per_item_yuan"] > r["thresholds"]["max_cost_per_item_yuan"]:
                flags.append("超预算")
            if r["thresholds"]["max_avg_latency_ms"] is not None and v["avg_ms_per_item"] is not None and v["avg_ms_per_item"] > r["thresholds"]["max_avg_latency_ms"]:
                flags.append("超延迟")
            flag_s = ("；" + "、".join(flags)) if flags else "；达标"
            print(f"  - {v['display_name']:<36} 质量 {fmt_pct(v['quality']):>6} | 单条 {fmt_cost(v['cost_per_item_yuan']):>9} | 平均 {fmt_ms(v['avg_ms_per_item']):>8}{flag_s}")
    print("\n->", out_path)


if __name__ == "__main__":
    main()