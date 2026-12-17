# -*- coding: utf-8 -*-
"""第 3 套任务集「代码修复 v1」测试判分器。

每条任务是一个独立的 Python 函数修复题：给 buggy_code + 报错，模型输出修复后的完整代码；
判分时把模型代码与 tests 拼在一起，在独立子进程里执行，全部断言通过得 1 分，否则 0 分。

用法：
  校验任务集（100 条，逐条验证 buggy 必挂、reference_fix 必过）：
    python scripts/score_codefix.py --check-dataset
  给模型输出打分（answers JSONL 每行 {"id":1,"output":"```python..."}）：
    python scripts/score_codefix.py --answers outputs/codefix_answers.jsonl \
        --out outputs/codefix_scores.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_TASKSET = os.path.join(ROOT, "data", "codefix_v1.jsonl")
DEFAULT_TIMEOUT = 5
CHECK_HELPER = (
    "def check(actual, expected):\n"
    "    assert actual == expected, f\"expected {expected!r}, got {actual!r}\"\n"
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_code(text):
    """去掉 Markdown 代码围栏，只保留代码正文。"""
    text = (text or "").strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1).strip()
    return text + "\n"


def run_test(code, tests, timeout=DEFAULT_TIMEOUT):
    script = code.rstrip() + "\n\n" + CHECK_HELPER + "\n" + tests.strip() + "\n"
    try:
        r = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout}s"
    if r.returncode == 0:
        return True, ""
    lines = [ln for ln in (r.stderr or "").splitlines() if ln.strip()]
    return False, lines[-1] if lines else f"returncode={r.returncode}"


def check_dataset(rows):
    errors = []
    if len(rows) != 100:
        errors.append(f"条数不是 100：{len(rows)}")
    if sorted(r.get("id") for r in rows) != list(range(1, 101)):
        errors.append("id 不是 1..100 且不重复")
    required = ["id", "category", "title", "language", "entrypoint", "buggy_code",
                "error", "input", "tests", "reference_fix", "judge"]
    for r in rows:
        i = r.get("id")
        for k in required:
            if k not in r or r[k] in (None, ""):
                errors.append(f"id={i} 缺字段或为空：{k}")
        if r.get("judge") != "test":
            errors.append(f"id={i} judge 应为 test")
        if r.get("language") != "python":
            errors.append(f"id={i} language 应为 python")
    cats = Counter(r.get("category") for r in rows)
    if len(cats) != 25 or any(v != 4 for v in cats.values()):
        errors.append(f"类别不是 25 类各 4 条：{len(cats)} 类")
    funcs = [r.get("entrypoint") for r in rows]
    if len(set(funcs)) != len(funcs):
        errors.append("entrypoint 有重复")

    # 逐条执行：buggy 必须失败，reference_fix 必须通过（并行提速）
    def verify(r):
        ok_b, msg_b = run_test(r["buggy_code"], r["tests"])
        ok_f, msg_f = run_test(r["reference_fix"], r["tests"])
        return r["id"], ok_b, msg_b, ok_f, msg_f

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for i, ok_b, msg_b, ok_f, msg_f in ex.map(verify, rows):
            if ok_b:
                errors.append(f"id={i} buggy_code 竟然通过测试")
            if not ok_f:
                errors.append(f"id={i} reference_fix 未通过测试：{msg_f}")
    return errors


def main():
    ap = argparse.ArgumentParser(description="代码修复 v1 测试判分器")
    ap.add_argument("--taskset", default=DEFAULT_TASKSET)
    ap.add_argument("--answers", default=None, help="模型输出 JSONL（id + output）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--check-dataset", action="store_true")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    args = ap.parse_args()

    rows = load_jsonl(args.taskset)

    if args.check_dataset:
        errs = check_dataset(rows)
        if errs:
            print("DATASET INVALID:")
            for e in errs:
                print(" -", e)
            sys.exit(1)
        print(f"DATASET OK: {len(rows)} items, 25 categories x 4, buggy fail + reference pass all verified")
        if not args.answers:
            return

    if not args.answers:
        print("需要 --answers，或使用 --check-dataset")
        return

    answers = load_jsonl(args.answers)
    ans_by_id = {r["id"]: r.get("output", r.get("code", "")) for r in answers}
    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(args.answers)), "codefix_scores.jsonl")
    sum_path = args.summary or (os.path.splitext(out_path)[0] + "_summary.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    def score_one(r):
        if r["id"] not in ans_by_id:
            return {"id": r["id"], "category": r["category"], "score": None,
                    "status": "missing", "detail": {}}
        code = extract_code(ans_by_id[r["id"]])
        ok, err = run_test(code, r["tests"], args.timeout)
        return {"id": r["id"], "category": r["category"], "score": 1 if ok else 0,
                "status": "scored", "detail": {"error": err} if not ok else {}}

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(score_one, rows))

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    scored = [x for x in results if x["status"] == "scored"]
    passed = sum(x["score"] for x in scored)
    by_cat = defaultdict(list)
    for x in scored:
        by_cat[x["category"]].append(x["score"])
    summary = {
        "taskset": os.path.abspath(args.taskset),
        "n_total": len(rows),
        "scored": len(scored),
        "missing": len(rows) - len(scored),
        "accuracy_overall": round(passed / len(scored), 4) if scored else None,
        "accuracy_by_category": {k: round(sum(v) / len(v), 4) for k, v in by_cat.items()},
    }
    with open(sum_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("scores ->", out_path)
    print("summary ->", sum_path)


if __name__ == "__main__":
    main()