# -*- coding: utf-8 -*-
"""汇总一次 matrix 运行：对每个模型 × 任务集调用对应判分器，输出 matrix_summary.json。

用法：
  python scripts/score_matrix.py --run-dir outputs/matrix/run_20261217 --judge-backend deepseek
  python scripts/score_matrix.py --run-dir outputs/matrix/run_20261217 --skip-existing

判分口径：
  - qa_v1：scripts/score.py（42 条 keyword 规则 + 158 条 DeepSeek 裁判，带缓存）
  - copywriting_v1：scripts/score_copywriting.py（规则判分）
  - codefix_v1：scripts/score_codefix.py（子进程执行测试）
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TASKSETS = ["qa_v1", "copywriting_v1", "codefix_v1"]
PY = sys.executable


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_cmd(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"命令失败 ({r.returncode}): {' '.join(cmd)}")


def score_one_model(model_dir, judge_backend, workers, skip_existing):
    model_key = os.path.basename(model_dir.rstrip("/\\"))
    summary_paths = {ts: os.path.join(model_dir, f"{ts}_score_summary.json") for ts in TASKSETS}
    answers_paths = {ts: os.path.join(model_dir, f"{ts}_answers.jsonl") for ts in TASKSETS}
    metrics_paths = {ts: os.path.join(model_dir, f"{ts}_metrics.json") for ts in TASKSETS}

    # QA：keyword + LLM 裁判
    if not (skip_existing and os.path.exists(summary_paths["qa_v1"])):
        run_cmd([
            PY, os.path.join(ROOT, "scripts", "score.py"),
            "--answers", answers_paths["qa_v1"],
            "--out", os.path.join(model_dir, "qa_v1_scores.jsonl"),
            "--summary", summary_paths["qa_v1"],
            "--judge-backend", judge_backend,
            "--workers", str(workers),
            "--cache", os.path.join(model_dir, "judge_cache.json"),
        ])
    # 商品文案：规则
    if not (skip_existing and os.path.exists(summary_paths["copywriting_v1"])):
        run_cmd([
            PY, os.path.join(ROOT, "scripts", "score_copywriting.py"),
            "--answers", answers_paths["copywriting_v1"],
            "--out", os.path.join(model_dir, "copywriting_v1_scores.jsonl"),
            "--summary", summary_paths["copywriting_v1"],
        ])
    # 代码修复：测试
    if not (skip_existing and os.path.exists(summary_paths["codefix_v1"])):
        run_cmd([
            PY, os.path.join(ROOT, "scripts", "score_codefix.py"),
            "--answers", answers_paths["codefix_v1"],
            "--out", os.path.join(model_dir, "codefix_v1_scores.jsonl"),
            "--summary", summary_paths["codefix_v1"],
        ])

    model_summary = load_json(os.path.join(model_dir, "model_summary.json"))
    out = {
        "model_key": model_key,
        "display_name": model_summary.get("display_name", model_key),
        "provider": model_summary.get("provider"),
        "family": model_summary.get("family"),
        "params_b": model_summary.get("params_b"),
        "quant": model_summary.get("quant"),
        "tasksets": {},
    }
    total_items = total_passed = 0
    total_infer_cost = 0.0
    total_judge_cost = 0.0
    total_seconds = 0.0
    accs = []
    for ts in TASKSETS:
        if not os.path.exists(summary_paths[ts]) or not os.path.exists(metrics_paths[ts]):
            print(f"  [skip] {model_key}/{ts}: 缺少 summary 或 metrics")
            continue
        s = load_json(summary_paths[ts])
        m = load_json(metrics_paths[ts])
        n = int(s.get("scored", s.get("n_total", 0)) or 0)
        acc = s.get("accuracy_overall")
        if acc is None:
            acc = s.get("accuracy")  # 兼容
        passed = round((acc or 0) * n)
        # 延迟 / 成本口径
        if m.get("provider") == "api" or "cost_est_yuan" in m:
            infer_seconds = m.get("wall_seconds")
            avg_ms = m.get("avg_latency_ms")
            cost = m.get("cost_est_yuan", 0.0)
        else:
            infer_seconds = m.get("infer_seconds")
            avg_ms = m.get("avg_ms_per_item")
            cost = m.get("gpu_cost_infer_est_yuan", 0.0)
        entry = {
            "n_items": n,
            "passed": passed,
            "accuracy": acc,
            "accuracy_by_category": s.get("accuracy_by_category", {}),
            "infer_seconds": infer_seconds,
            "avg_ms_per_item": avg_ms,
            "infer_cost_est_yuan": cost,
            "cost_per_item_yuan": round(cost / n, 6) if n and cost is not None else None,
            "gpu_memory": m.get("gpu_memory"),
            "errors": m.get("errors", 0),
        }
        if ts == "qa_v1":
            entry["accuracy_keyword"] = s.get("accuracy_keyword")
            entry["accuracy_llm"] = s.get("accuracy_llm")
            entry["judge_cost_est_yuan"] = s.get("judge_cost_est_yuan", 0.0)
            total_judge_cost += float(s.get("judge_cost_est_yuan", 0.0) or 0.0)
        out["tasksets"][ts] = entry
        total_items += n
        total_passed += passed
        if cost is not None:
            total_infer_cost += float(cost)
        if infer_seconds is not None:
            total_seconds += float(infer_seconds)
        if acc is not None:
            accs.append(float(acc))

    out["total_items"] = total_items
    out["total_passed"] = total_passed
    out["weighted_accuracy"] = round(total_passed / total_items, 4) if total_items else None
    out["macro_accuracy"] = round(sum(accs) / len(accs), 4) if accs else None
    out["total_infer_seconds"] = round(total_seconds, 2) if total_seconds else None
    out["avg_ms_per_item_all"] = round(total_seconds * 1000 / total_items, 1) if total_items and total_seconds else None
    out["total_infer_cost_est_yuan"] = round(total_infer_cost, 4)
    out["total_judge_cost_est_yuan"] = round(total_judge_cost, 4)
    out["avg_cost_per_item_yuan"] = round(total_infer_cost / total_items, 6) if total_items else None
    return out


def main():
    ap = argparse.ArgumentParser(description="汇总矩阵评测（多模型 × 三套任务集）")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--judge-backend", default="deepseek", choices=["deepseek", "none"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-existing", action="store_true", help="已有 *_score_summary.json 的任务集跳过判分")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    model_dirs = []
    for name in sorted(os.listdir(run_dir)):
        d = os.path.join(run_dir, name)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "model_summary.json")):
            model_dirs.append(d)
    if not model_dirs:
        print("在 run-dir 下没找到任何模型输出目录（需含 model_summary.json）：", run_dir)
        sys.exit(1)

    models = {}
    for d in model_dirs:
        print(f"\n=== scoring {os.path.basename(d)} ===", flush=True)
        models[os.path.basename(d)] = score_one_model(d, args.judge_backend, args.workers, args.skip_existing)

    summary = {
        "run_dir": run_dir,
        "judge_backend": args.judge_backend,
        "tasksets": TASKSETS,
        "models": models,
        "generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_path = os.path.join(run_dir, "matrix_summary.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== MATRIX SUMMARY ===")
    print(f"{'model':<18} {'QA':>7} {'文案':>7} {'代码':>7} {'加权':>7} {'总耗时s':>8} {'推理成本¥':>9}")
    for k, m in models.items():
        ts = m["tasksets"]
        qa = ts.get("qa_v1", {}).get("accuracy")
        cw = ts.get("copywriting_v1", {}).get("accuracy")
        cf = ts.get("codefix_v1", {}).get("accuracy")
        def fmt(x):
            return f"{x*100:.1f}%" if isinstance(x, (int, float)) else "-"
        print(f"{k:<18} {fmt(qa):>7} {fmt(cw):>7} {fmt(cf):>7} {fmt(m.get('weighted_accuracy')):>7} "
              f"{m.get('total_infer_seconds') or 0:>8} {m.get('total_infer_cost_est_yuan') or 0:>9.4f}")
    print("\n->", out_path)


if __name__ == "__main__":
    main()