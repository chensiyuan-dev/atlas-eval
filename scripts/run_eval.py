# W3-④ 一条命令完整评测：推理 → 判分 → 三指标报告
# 在 AutoDL GPU 机器上（仓库根目录）运行：
#   python scripts/run_eval.py --taskset data/qa_v1.jsonl --gpu-price 1.98
# 本地无 GPU 调逻辑（复用已有推理结果，跳过推理）：
#   python scripts/run_eval.py --skip-infer --answers outputs/qwen7b_answers_v0.jsonl \
#       --taskset data/qa_v0.jsonl --gpu-price 1.98 --judge-backend none
# 输出目录 outputs/run_<时间戳>/：answers.jsonl、scores.jsonl、meta.json、metrics.json、report.md
# 三指标：准确率（判分）、耗时（推理 wall time）、成本（GPU时租估算 + 裁判API估算）
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_SEED = 42


def read_version():
    """项目版本号唯一来源：仓库根目录 VERSION 文件。"""
    try:
        with open(os.path.join(ROOT, "VERSION"), encoding="utf-8") as f:
            return f.read().strip() or "unknown"
    except OSError:
        return "unknown"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def run_inference(taskset, model, out_path, limit, seed=DEFAULT_SEED):
    """vLLM 离线批量推理，参数与 W2 run_batch.py 一致，保证可复现。"""
    from vllm import LLM, SamplingParams  # 延迟导入：本地 --skip-infer 不需要装 vllm

    rows = load_jsonl(taskset)
    if limit:
        rows = rows[:limit]
    print(f"loaded {len(rows)} items from {taskset}")
    llm = LLM(model=model, gpu_memory_utilization=0.90, max_model_len=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=512, seed=seed)
    msgs = [[{"role": "user", "content": r["input"]}] for r in rows]
    t0 = time.time()
    outs = llm.chat(msgs, sp)
    dt = time.time() - t0
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for r, o in zip(rows, outs):
            rec = dict(r)
            rec["output"] = o.outputs[0].text
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"INFERENCE DONE {len(rows)} items in {dt:.1f}s -> {out_path}")
    return {"n_items": len(rows), "infer_seconds": round(dt, 2),
            "items_per_second": round(len(rows) / dt, 3) if dt > 0 else None,
            "avg_ms_per_item": round(dt * 1000 / len(rows), 1) if rows else None}


def main():
    ap = argparse.ArgumentParser(description="Atlas 一条命令评测：推理+判分+三指标")
    ap.add_argument("--taskset", required=True, help="任务集 JSONL，如 data/qa_v1.jsonl")
    ap.add_argument("--model", default="/root/autodl-tmp/Qwen2.5-7B-Instruct")
    ap.add_argument("--gpu-price", type=float, default=0.0, help="租卡时租价 元/小时（AutoDL页面实时价）")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-infer", action="store_true", help="跳过推理，复用 --answers（本地调逻辑用）")
    ap.add_argument("--answers", default=None, help="--skip-infer 时必填：已有推理结果 JSONL")
    ap.add_argument("--judge-backend", choices=["deepseek", "none"], default="deepseek")
    ap.add_argument("--judge-model", default="deepseek-chat")
    ap.add_argument("--judge-price-in", type=float, default=2.0)
    ap.add_argument("--judge-price-out", type=float, default=8.0)
    ap.add_argument("--infer-seconds", type=float, default=None,
                    help="--skip-infer 时手工填入真实推理耗时（如 W2 的 6.8），否则耗时记为未知")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help=f"随机种子（默认 {DEFAULT_SEED}，写入 SamplingParams 与 metrics.json）")
    args = ap.parse_args()

    if args.skip_infer and not args.answers:
        print("错误：--skip-infer 需要 --answers 指向已有推理结果"); sys.exit(1)

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(ROOT, "outputs", f"run_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    # 1) 推理
    if args.skip_infer:
        answers_path = os.path.abspath(args.answers)
        n = len(load_jsonl(answers_path))
        infer = {"n_items": n, "infer_seconds": args.infer_seconds,
                 "items_per_second": round(n / args.infer_seconds, 3) if args.infer_seconds else None,
                 "avg_ms_per_item": round(args.infer_seconds * 1000 / n, 1) if args.infer_seconds else None,
                 "note": "skip-infer 复用已有结果" + ("" if args.infer_seconds else "；耗时未知")}
    else:
        answers_path = os.path.join(out_dir, "answers.jsonl")
        infer = run_inference(args.taskset, args.model, answers_path, args.limit, args.seed)

    # 2) 判分（调 score.py，逻辑独立可单跑）
    scores_path = os.path.join(out_dir, "scores.jsonl")
    cmd = [sys.executable, os.path.join(HERE, "score.py"),
           "--answers", answers_path, "--out", scores_path,
           "--summary", os.path.join(out_dir, "score_summary.json"),
           "--cache", os.path.join(out_dir, "judge_cache.json"),
           "--judge-backend", args.judge_backend, "--judge-model", args.judge_model,
           "--judge-price-in", str(args.judge_price_in), "--judge-price-out", str(args.judge_price_out)]
    print("SCORING:", " ".join(cmd))
    sp = subprocess.run(cmd)
    if sp.returncode not in (0, 2):  # 2=部分条目判分失败，仍出报告但标注
        print("判分脚本异常退出"); sys.exit(sp.returncode)
    with open(os.path.join(out_dir, "score_summary.json"), encoding="utf-8") as f:
        score_sum = json.load(f)

    # 3) 三指标
    wall = round(time.time() - t_start, 2)
    gpu_cost = round(args.gpu_price * wall / 3600, 4) if args.gpu_price > 0 else None
    judge_cost = score_sum.get("judge_cost_est_yuan") or 0.0
    total_cost = round((gpu_cost or 0) + judge_cost, 4) if gpu_cost is not None else None
    n = infer["n_items"]
    metrics = {
        "version": read_version(),
        "taskset": os.path.abspath(args.taskset),
        "taskset_sha256": sha256_file(args.taskset),
        "model": args.model if not args.skip_infer else "（skip-infer，见answers来源）",
        "sampling": {"temperature": 0.0, "max_tokens": 512, "seed": args.seed},
        "accuracy": {
            "overall": score_sum["accuracy_overall"],
            "keyword": score_sum["accuracy_keyword"],
            "llm": score_sum["accuracy_llm"],
            "by_category": score_sum["accuracy_by_category"],
            "scored": score_sum["scored"], "pending": score_sum["pending"], "error": score_sum["error"],
        },
        "latency": infer,
        "cost": {
            "gpu_price_yuan_per_hour": args.gpu_price,
            "script_wall_seconds": wall,
            "gpu_cost_est_yuan": gpu_cost,
            "judge_cost_est_yuan": judge_cost,
            "total_est_yuan": total_cost,
            "per_item_est_yuan": round(total_cost / n, 5) if total_cost is not None and n else None,
            "note": "GPU成本按脚本运行窗口估算；实际计费从开机起算（含装环境/下载模型），以AutoDL账单为准",
        },
        "judge_backend": args.judge_backend,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 4) Markdown 报告
    scores = load_jsonl(scores_path)
    fails = [r for r in scores if r["status"] == "scored" and r["score"] == 0]
    answers = {r["id"]: r for r in load_jsonl(answers_path)}
    lines = [
        f"# Atlas 评测报告 · {ts}",
        "",
        f"- 版本：Atlas v{read_version()} · seed={args.seed}",
        f"- 任务集：`{args.taskset}`（{n} 条，sha256 `{metrics['taskset_sha256'][:16]}…`）",
        f"- 模型：{metrics['model']}，temperature=0，max_tokens=512，seed={args.seed}",
        f"- 判分：keyword 规则 + {args.judge_backend} 裁判（{args.judge_model}）",
        "",
        "## 三指标",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 准确率（已判 {score_sum['scored']}/{n}） | {score_sum['accuracy_overall']} |",
        f"| keyword 子集 | {score_sum['accuracy_keyword']}（{score_sum['n_keyword']} 条） |",
        f"| llm 子集 | {score_sum['accuracy_llm']}（{score_sum['n_llm']} 条） |",
        f"| 推理耗时 | {infer['infer_seconds']} s（{infer['avg_ms_per_item']} ms/条） |",
        f"| GPU 成本估算 | ¥{gpu_cost}（{args.gpu_price} 元/时 × {wall} s） |",
        f"| 裁判 API 估算 | ¥{judge_cost} |",
        f"| 单次总成本估算 | ¥{total_cost}（单条 ¥{metrics['cost']['per_item_est_yuan']}） |",
        "",
        "> 成本为估算：GPU 按脚本窗口计，实际账单含开机后装环境时间；裁判按牌价计。",
        "",
        "## 分类别准确率",
        "",
        "| 类别 | 准确率 |",
        "|---|---|",
    ]
    for c, a in score_sum["accuracy_by_category"].items():
        lines.append(f"| {c} | {a} |")
    if score_sum["pending"]:
        lines += ["", f"> 注意：{score_sum['pending']} 条 llm 题挂起未判（--judge-backend none），准确率仅覆盖已判部分。"]
    if score_sum["error"]:
        lines += ["", f"> 警告：{score_sum['error']} 条判分失败，见 score_summary.json。"]
    lines += ["", f"## 失败样例（前 10 / 共 {len(fails)}）", ""]
    for r in fails[:10]:
        a = answers.get(r["id"], {})
        reason = r.get("detail", {}).get("reason") or ("缺词: " + ",".join(r.get("detail", {}).get("missing", [])))
        lines.append(f"- **id {r['id']}**（{r['category']}）{reason}")
        lines.append(f"  - 问：{a.get('input', '')[:60]}")
        lines.append(f"  - 答（截断）：{(a.get('output') or '')[:80].replace(chr(10), ' ')}")
    lines += [
        "", "## 复现", "",
        "```bash",
        f"python scripts/run_eval.py --taskset {args.taskset} --gpu-price {args.gpu_price}",
        "```", "",
        f"产物目录：`{out_dir}`（answers / scores / meta / metrics / report）", "",
    ]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"argv": sys.argv, "metrics_file": "metrics.json"}, f, ensure_ascii=False, indent=2)

    print("\n===== 评测完成 =====")
    print(f"准确率 {score_sum['accuracy_overall']} | 耗时 {infer['infer_seconds']}s | 总成本估算 ¥{total_cost}")
    print(f"报告 -> {os.path.join(out_dir, 'report.md')}")


if __name__ == "__main__":
    main()