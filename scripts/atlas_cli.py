# -*- coding: utf-8 -*-
"""Atlas 评测台统一 CLI（2027-03 W4）。

一条命令完成评测 / 汇总 / 推荐 / 报告，并把可复现信息写入 manifest：
  - single : 单任务集完整流程（推理 → 判分 → metrics.json → report.md）
  - matrix : 多模型 × 多任务集完整流程（推理 → 判分 → matrix_summary → 推荐 → 报告）
  - report : 已有 matrix run 目录，只重算推荐并重新生成报告

设计原则：
  - 只做参数编排与可复现清单，不复制已有脚本的业务逻辑；
  - 每一步都调用仓库里已有的独立脚本（run_eval.py / run_matrix.py / score_matrix.py / recommend.py / make_report_v2.py）；
  - 输出 `cli_manifest.json`：版本、seed、argv、每步命令、输入/输出 sha256，便于复现和审计。

示例：
  python scripts/atlas_cli.py --help
  python scripts/atlas_cli.py single --taskset data/qa_v0.jsonl --skip-infer \
      --answers outputs/qwen7b_answers_v0.jsonl --judge-backend none --out-dir outputs/cli_smoke
  python scripts/atlas_cli.py matrix --run-dir outputs/matrix/run_20261217 --skip-infer \
      --skip-existing --judge-backend deepseek --report-out docs/report_v2.md
  python scripts/atlas_cli.py report --run-dir outputs/matrix/run_20261217 --out docs/report_v2.md
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
PY = sys.executable
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "models.json")
DEFAULT_RULES = os.path.join(ROOT, "configs", "recommendation_v0.json")
DEFAULT_RUN_DIR = os.path.join(ROOT, "outputs", "matrix", "run_20261217")


def read_version():
    try:
        with open(os.path.join(ROOT, "VERSION"), encoding="utf-8") as f:
            return f.read().strip() or "unknown"
    except OSError:
        return "unknown"


def sha256_file(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rel_or_abs(path):
    """尽量保存相对于仓库根目录的路径，方便跨机器阅读；不存在的路径保留原值。"""
    if not path:
        return None
    ap = os.path.abspath(path)
    try:
        rel = os.path.relpath(ap, ROOT)
        if not rel.startswith(".."):
            return rel.replace("\\", "/")
    except ValueError:
        pass
    return ap


def fmt_cmd(cmd):
    return " ".join(shlex.quote(str(c)) for c in cmd)


def run_step(cmd, steps, dry_run=False):
    print("\n$", fmt_cmd(cmd), flush=True)
    step = {
        "command": [str(c) for c in cmd],
        "command_display": fmt_cmd(cmd),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if dry_run:
        step["dry_run"] = True
        steps.append(step)
        return 0
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    step["returncode"] = r.returncode
    step["seconds"] = round(time.time() - t0, 2)
    step["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    steps.append(step)
    if r.returncode != 0:
        raise SystemExit(f"步骤失败（returncode={r.returncode}）：{fmt_cmd(cmd)}")
    return r.returncode


def write_manifest(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def output_hashes(paths):
    return {rel_or_abs(p): sha256_file(p) for p in paths if p and os.path.isfile(p)}


# ---------------------------------------------------------------------------
# single：单任务集完整流程
# ---------------------------------------------------------------------------
def cmd_single(args):
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(
        ROOT, "outputs", "cli_single_" + time.strftime("%Y%m%d_%H%M%S")
    )
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    if args.skip_infer and not args.answers:
        raise SystemExit("错误：--skip-infer 需要 --answers 指向已有推理结果")

    taskset = os.path.abspath(args.taskset)
    cmd = [PY, os.path.join(SCRIPTS, "run_eval.py"),
           "--taskset", taskset,
           "--model", args.model,
           "--gpu-price", str(args.gpu_price),
           "--out-dir", out_dir,
           "--judge-backend", args.judge_backend,
           "--judge-model", args.judge_model,
           "--seed", str(args.seed)]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.skip_infer:
        cmd += ["--skip-infer", "--answers", os.path.abspath(args.answers)]
        if args.infer_seconds is not None:
            cmd += ["--infer-seconds", str(args.infer_seconds)]

    steps = []
    run_step(cmd, steps, dry_run=args.dry_run)
    if args.dry_run:
        return

    manifest = {
        "tool": "atlas_cli",
        "version": read_version(),
        "mode": "single",
        "seed": args.seed,
        "argv": [sys.executable] + sys.argv,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "taskset": rel_or_abs(taskset),
        "taskset_sha256": sha256_file(taskset),
        "answers_input": rel_or_abs(args.answers) if args.answers else None,
        "answers_sha256": sha256_file(args.answers) if args.answers else None,
        "steps": steps,
        "outputs": output_hashes([
            os.path.join(out_dir, "answers.jsonl"),
            os.path.join(out_dir, "scores.jsonl"),
            os.path.join(out_dir, "metrics.json"),
            os.path.join(out_dir, "report.md"),
            os.path.join(out_dir, "meta.json"),
        ]),
        "out_dir": rel_or_abs(out_dir),
    }
    write_manifest(os.path.join(out_dir, "cli_manifest.json"), manifest)
    print(f"\n[atlas cli] 完成；报告：{os.path.join(out_dir, 'report.md')}")
    print(f"[atlas cli] 可复现清单：{os.path.join(out_dir, 'cli_manifest.json')}")


# ---------------------------------------------------------------------------
# matrix：多模型 × 多任务集完整流程
# ---------------------------------------------------------------------------
def parse_models(args):
    cfg = load_json(args.config)
    all_keys = list(cfg.get("models", {}).keys())
    if args.models:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
        unknown = [m for m in selected if m not in cfg.get("models", {})]
        if unknown:
            raise SystemExit(f"未知模型 key：{unknown}；可选：{all_keys}")
        return selected
    if args.all_models:
        return all_keys
    # 默认：沿用 run_matrix 语义，显式要求指定模型或 --all-models 时更安全；
    # 但为了“一条命令跑完整流程”，matrix 默认跑配置里的全部模型。
    return all_keys


def cmd_matrix(args):
    run_dir = os.path.abspath(args.run_dir) if args.run_dir else os.path.join(
        ROOT, "outputs", "matrix", "cli_run_" + time.strftime("%Y%m%d_%H%M%S")
    )
    if not args.dry_run:
        os.makedirs(run_dir, exist_ok=True)
    models = parse_models(args)

    steps = []
    # 1) 推理（可按 --skip-infer 跳过，复用已有 answers）
    if not args.skip_infer:
        for mk in models:
            cmd = [PY, os.path.join(SCRIPTS, "run_matrix.py"),
                   "--config", os.path.abspath(args.config),
                   "--model", mk,
                   "--run-dir", run_dir]
            if args.gpu_price is not None:
                cmd += ["--gpu-price", str(args.gpu_price)]
            if args.tasksets:
                cmd += ["--tasksets", args.tasksets]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if args.seed is not None:
                cmd += ["--seed", str(args.seed)]
            run_step(cmd, steps, dry_run=args.dry_run)

    # 2) 判分 + 汇总
    cmd = [PY, os.path.join(SCRIPTS, "score_matrix.py"),
           "--run-dir", run_dir,
           "--judge-backend", args.judge_backend,
           "--workers", str(args.workers)]
    if args.skip_existing:
        cmd.append("--skip-existing")
    run_step(cmd, steps, dry_run=args.dry_run)
    if args.dry_run:
        return

    # 3) 推荐
    rec_out = os.path.join(run_dir, "recommendation.json")
    cmd = [PY, os.path.join(SCRIPTS, "recommend.py"),
           "--run-dir", run_dir,
           "--rules", os.path.abspath(args.rules),
           "--out", rec_out]
    run_step(cmd, steps, dry_run=args.dry_run)

    # 4) 报告
    report_out = os.path.abspath(args.report_out) if args.report_out else os.path.join(ROOT, "docs", "report_v2.md")
    cmd = [PY, os.path.join(SCRIPTS, "make_report_v2.py"),
           "--run-dir", run_dir,
           "--out", report_out]
    run_step(cmd, steps, dry_run=args.dry_run)

    manifest = {
        "tool": "atlas_cli",
        "version": read_version(),
        "mode": "matrix",
        "seed": args.seed if args.seed is not None else load_json(args.config).get("seed", 42),
        "argv": [sys.executable] + sys.argv,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": rel_or_abs(run_dir),
        "models": models,
        "tasksets": args.tasksets or "all",
        "skip_infer": bool(args.skip_infer),
        "skip_existing": bool(args.skip_existing),
        "judge_backend": args.judge_backend,
        "config": rel_or_abs(args.config),
        "config_sha256": sha256_file(args.config),
        "rules": rel_or_abs(args.rules),
        "rules_sha256": sha256_file(args.rules),
        "steps": steps,
        "outputs": output_hashes([
            os.path.join(run_dir, "matrix_summary.json"),
            os.path.join(run_dir, "recommendation.json"),
            report_out,
        ]),
        "report_out": rel_or_abs(report_out),
    }
    write_manifest(os.path.join(run_dir, "cli_manifest.json"), manifest)
    print(f"\n[atlas cli] 完成；汇总：{os.path.join(run_dir, 'matrix_summary.json')}")
    print(f"[atlas cli] 推荐：{os.path.join(run_dir, 'recommendation.json')}")
    print(f"[atlas cli] 报告：{report_out}")
    print(f"[atlas cli] 可复现清单：{os.path.join(run_dir, 'cli_manifest.json')}")


# ---------------------------------------------------------------------------
# report：已有 matrix run，只重算推荐 + 报告
# ---------------------------------------------------------------------------
def cmd_report(args):
    run_dir = os.path.abspath(args.run_dir or DEFAULT_RUN_DIR)
    if not os.path.isdir(run_dir):
        raise SystemExit(f"run 目录不存在：{run_dir}")
    if not os.path.isfile(os.path.join(run_dir, "matrix_summary.json")):
        raise SystemExit(f"缺少 matrix_summary.json：{run_dir}（请先跑 matrix 或 score_matrix.py）")
    report_out = os.path.abspath(args.out) if args.out else os.path.join(ROOT, "docs", "report_v2.md")
    rec_out = os.path.join(run_dir, "recommendation.json")
    steps = []

    cmd = [PY, os.path.join(SCRIPTS, "recommend.py"),
           "--run-dir", run_dir,
           "--rules", os.path.abspath(args.rules),
           "--out", rec_out]
    run_step(cmd, steps, dry_run=args.dry_run)
    if args.dry_run:
        return

    cmd = [PY, os.path.join(SCRIPTS, "make_report_v2.py"),
           "--run-dir", run_dir,
           "--out", report_out]
    run_step(cmd, steps, dry_run=args.dry_run)

    manifest = {
        "tool": "atlas_cli",
        "version": read_version(),
        "mode": "report",
        "argv": [sys.executable] + sys.argv,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": rel_or_abs(run_dir),
        "rules": rel_or_abs(args.rules),
        "steps": steps,
        "outputs": output_hashes([rec_out, report_out]),
        "report_out": rel_or_abs(report_out),
    }
    write_manifest(os.path.join(run_dir, "cli_manifest.json"), manifest)
    print(f"\n[atlas cli] 报告：{report_out}")
    print(f"[atlas cli] 可复现清单：{os.path.join(run_dir, 'cli_manifest.json')}")


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        prog="atlas_cli.py",
        description="Atlas 评测台统一 CLI：一条命令跑完整流程，并生成可复现报告与清单",
        epilog="子命令：single（单任务集）、matrix（多模型矩阵）、report（由已有汇总重出报告）",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # single
    s = sub.add_parser("single", help="单任务集完整流程：推理 → 判分 → metrics → report")
    s.add_argument("--taskset", required=True, help="任务集 JSONL，如 data/qa_v1.jsonl")
    s.add_argument("--model", default="/root/autodl-tmp/Qwen2.5-7B-Instruct",
                   help="vLLM 模型路径；--skip-infer 时可任意填")
    s.add_argument("--gpu-price", type=float, default=0.0, help="GPU 时租价 元/小时")
    s.add_argument("--out-dir", default=None, help="产物目录，默认 outputs/cli_single_<时间戳>")
    s.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟）")
    s.add_argument("--skip-infer", action="store_true", help="跳过推理，复用 --answers")
    s.add_argument("--answers", default=None, help="已有推理结果 JSONL（--skip-infer 必填）")
    s.add_argument("--infer-seconds", type=float, default=None, help="复用答案时手工填真实推理耗时")
    s.add_argument("--judge-backend", choices=["deepseek", "none"], default="deepseek")
    s.add_argument("--judge-model", default="deepseek-chat")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不实际运行")
    s.set_defaults(func=cmd_single)

    # matrix
    m = sub.add_parser("matrix", help="多模型 × 多任务集完整流程：推理 → 判分 → 推荐 → 报告")
    m.add_argument("--run-dir", default=DEFAULT_RUN_DIR, help="matrix 运行目录（默认 archive 20261217）")
    m.add_argument("--config", default=DEFAULT_CONFIG, help="模型配置 JSON（默认 configs/models.json）")
    m.add_argument("--models", default=None, help="逗号分隔模型 key；默认配置中的全部模型")
    m.add_argument("--all-models", action="store_true", help="显式跑配置中的全部模型")
    m.add_argument("--tasksets", default=None, help="逗号分隔任务集 key，默认全部")
    m.add_argument("--gpu-price", type=float, default=None, help="GPU 时租价（覆盖配置）")
    m.add_argument("--limit", type=int, default=None, help="每个任务集只跑前 N 条（冒烟）")
    m.add_argument("--seed", type=int, default=None)
    m.add_argument("--skip-infer", action="store_true", help="复用 run-dir 已有 answers，不重新推理")
    m.add_argument("--skip-existing", action="store_true", help="已有判分汇总时跳过判分")
    m.add_argument("--judge-backend", choices=["deepseek", "none"], default="deepseek")
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--rules", default=DEFAULT_RULES, help="推荐规则 JSON")
    m.add_argument("--report-out", default=None, help="报告输出路径，默认 docs/report_v2.md")
    m.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不实际运行")
    m.set_defaults(func=cmd_matrix)

    # report
    r = sub.add_parser("report", help="已有 matrix 汇总，只重算推荐并重新生成报告")
    r.add_argument("--run-dir", default=DEFAULT_RUN_DIR, help="matrix 运行目录")
    r.add_argument("--rules", default=DEFAULT_RULES, help="推荐规则 JSON")
    r.add_argument("--out", default=None, help="报告输出路径，默认 docs/report_v2.md")
    r.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不实际运行")
    r.set_defaults(func=cmd_report)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "dry_run", False):
        print("[atlas cli] dry-run：只打印命令，不执行、不写 manifest")
    args.func(args)


if __name__ == "__main__":
    main()