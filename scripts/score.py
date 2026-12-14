# W3-③ 判分脚本：规则(keyword) + LLM 兜底判分
# 用法示例：
#   本地免费调逻辑（llm题先挂起）：
#     python scripts/score.py --answers outputs/qwen7b_answers_v0.jsonl --judge-backend none
#   真实判分（llm题交给 DeepSeek 裁判，走 DEEPSEEK_API_KEY 环境变量）：
#     python scripts/score.py --answers outputs/qwen7b_answers_v0.jsonl --judge-backend deepseek
#   只测几条：加 --ids 1,7,20
# 输出：逐条得分 JSONL + 汇总 JSON（准确率/分类别正确率/裁判token与估算成本）
# 只用 Python 标准库，任何机器无需 pip 安装即可运行。
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.request

PROMPT_VERSION = "v1"
DEFAULT_BASE_URL = "https://api.deepseek.com"
# deepseek-chat 官网牌价（缓存未命中）：输入 2 元/百万token，输出 8 元/百万token。
# 仅作估算默认值，实际以账单为准，可用 --judge-price-in / --judge-price-out 覆盖。
DEFAULT_PRICE_IN = 2.0
DEFAULT_PRICE_OUT = 8.0

JUDGE_SYSTEM = (
    "你是电商客服质检裁判。给你用户问题、期望答案要点（不是逐字标准答案）、模型回答。"
    "判定模型回答是否合格：覆盖全部核心要点、方向正确、无严重事实错误或遗漏关键动作，判1；"
    "遗漏核心要点、答非所问、方向错误，判0。措辞不同不扣分。"
    '只输出JSON：{"score": 0或1, "reason": "20字以内理由"}'
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def keyword_score(row):
    """规则判分：答案必须包含全部 keywords 才算对。"""
    out = row.get("output") or ""
    kws = row.get("keywords") or []
    missing = [k for k in kws if k not in out]
    return (1 if not missing else 0), {"missing": missing}


def cache_key(row, judge_model):
    """同一题+同一答案+同一裁判模型+同一提示词版本 → 命中缓存，不重复花钱。"""
    raw = json.dumps(
        [PROMPT_VERSION, judge_model, row["id"], row.get("expected", ""), row.get("output", "")],
        ensure_ascii=False,
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def call_deepseek(row, api_key, base_url, judge_model, timeout=60, retries=3):
    """调一次裁判模型，返回 (score, detail, usage)。失败重试，最终失败抛异常。"""
    user = (
        f"【用户问题】{row['input']}\n"
        f"【期望要点】{row.get('expected', '')}\n"
        f"【模型回答】{row.get('output', '')}"
    )
    body = json.dumps(
        {
            "model": judge_model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": 200,
            "stream": False,
        }
    ).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            score = None
            try:
                score = int(json.loads(content).get("score"))
            except Exception:
                m = re.search(r'"?score"?\s*[:：]\s*([01])', content)
                if m:
                    score = int(m.group(1))
                elif content and content[0] in "01":
                    score = int(content[0])
            if score not in (0, 1):
                raise ValueError(f"裁判输出无法解析: {content[:120]}")
            reason = ""
            try:
                reason = json.loads(content).get("reason", "")
            except Exception:
                pass
            return score, {"reason": reason}, {
                "in": usage.get("prompt_tokens", 0),
                "out": usage.get("completion_tokens", 0),
            }
        except Exception as e:  # 网络/限流/解析错误统一重试
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 * (2 ** attempt))
    raise RuntimeError(f"id={row['id']} 裁判调用失败: {last_err}")


def main():
    ap = argparse.ArgumentParser(description="Atlas 判分器：keyword 规则 + LLM 兜底")
    ap.add_argument("--answers", required=True, help="推理结果 JSONL（六字段+output）")
    ap.add_argument("--out", default=None, help="逐条得分输出路径，默认 <answers同目录>/scores.jsonl")
    ap.add_argument("--summary", default=None, help="汇总 JSON 路径，默认 <out>_summary.json")
    ap.add_argument("--judge-backend", choices=["deepseek", "none"], default="deepseek",
                    help="llm题判分后端；none=挂起不判（免费调逻辑用）")
    ap.add_argument("--judge-model", default="deepseek-chat")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--ids", default=None, help="只判这些id，逗号分隔，如 1,7,20")
    ap.add_argument("--limit", type=int, default=None, help="只判前N条")
    ap.add_argument("--workers", type=int, default=4, help="裁判并发数")
    ap.add_argument("--cache", default=None, help="裁判缓存文件，默认 <out同目录>/judge_cache.json")
    ap.add_argument("--judge-price-in", type=float, default=DEFAULT_PRICE_IN, help="元/百万输入token")
    ap.add_argument("--judge-price-out", type=float, default=DEFAULT_PRICE_OUT, help="元/百万输出token")
    args = ap.parse_args()

    rows = load_jsonl(args.answers)
    if args.ids:
        want = {int(x) for x in args.ids.split(",")}
        rows = [r for r in rows if r["id"] in want]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("没有可判分的行"); sys.exit(1)

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(args.answers)), "scores.jsonl")
    sum_path = args.summary or (os.path.splitext(out_path)[0] + "_summary.json")
    cache_path = args.cache or os.path.join(os.path.dirname(os.path.abspath(out_path)), "judge_cache.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if args.judge_backend == "deepseek" and not api_key:
        print("错误：--judge-backend deepseek 需要环境变量 DEEPSEEK_API_KEY"); sys.exit(1)

    results = [None] * len(rows)
    llm_jobs = []  # (结果槽位, row, cache_key)
    tok_in = tok_out = 0
    cache_hits = 0

    # 第一遍：keyword 本地判 + llm 查缓存
    for i, r in enumerate(rows):
        base = {k: r.get(k) for k in ("id", "category", "judge")}
        if r.get("judge") == "keyword":
            s, detail = keyword_score(r)
            results[i] = {**base, "score": s, "status": "scored", "detail": detail}
        else:
            ck = cache_key(r, args.judge_model)
            if ck in cache:
                c = cache[ck]
                results[i] = {**base, "score": c["score"], "status": "scored",
                              "detail": {**c.get("detail", {}), "cached": True}}
                cache_hits += 1
            elif args.judge_backend == "none":
                results[i] = {**base, "score": None, "status": "pending", "detail": {}}
            else:
                llm_jobs.append((i, r, ck))

    # 第二遍：llm 题并发调裁判
    errors = []
    if llm_jobs:
        print(f"LLM裁判：{len(llm_jobs)} 条待判（缓存命中 {cache_hits}），模型 {args.judge_model}，并发 {args.workers}")
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(call_deepseek, r, api_key, args.base_url, args.judge_model): (i, r, ck)
                    for i, r, ck in llm_jobs}
            done = 0
            for fut in cf.as_completed(futs):
                i, r, ck = futs[fut]
                base = {k: r.get(k) for k in ("id", "category", "judge")}
                try:
                    s, detail, usage = fut.result()
                    tok_in += usage["in"]; tok_out += usage["out"]
                    cache[ck] = {"score": s, "detail": detail}
                    results[i] = {**base, "score": s, "status": "scored", "detail": detail}
                except Exception as e:
                    errors.append(str(e))
                    results[i] = {**base, "score": None, "status": "error", "detail": {"error": str(e)}}
                done += 1
                if done % 20 == 0 or done == len(llm_jobs):
                    print(f"  进度 {done}/{len(llm_jobs)}")

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 汇总
    scored = [r for r in results if r["status"] == "scored"]
    pending = [r for r in results if r["status"] == "pending"]
    errs = [r for r in results if r["status"] == "error"]
    kw = [r for r in scored if r["judge"] == "keyword"]
    lm = [r for r in scored if r["judge"] == "llm"]

    def acc(rs):
        return round(sum(r["score"] for r in rs) / len(rs), 4) if rs else None

    by_cat = {}
    for r in scored:
        by_cat.setdefault(r["category"], []).append(r)
    judge_cost = round(tok_in / 1e6 * args.judge_price_in + tok_out / 1e6 * args.judge_price_out, 6)
    summary = {
        "answers_file": os.path.abspath(args.answers),
        "total": len(results),
        "scored": len(scored), "pending": len(pending), "error": len(errs),
        "accuracy_overall": acc(scored),
        "accuracy_keyword": acc(kw), "n_keyword": len(kw),
        "accuracy_llm": acc(lm), "n_llm": len(lm),
        "accuracy_by_category": {c: acc(rs) for c, rs in sorted(by_cat.items())},
        "judge_backend": args.judge_backend, "judge_model": args.judge_model if llm_jobs or cache_hits else None,
        "judge_cache_hits": cache_hits,
        "judge_tokens": {"in": tok_in, "out": tok_out},
        "judge_cost_est_yuan": judge_cost,
        "judge_price_yuan_per_M": {"in": args.judge_price_in, "out": args.judge_price_out},
        "errors": errors[:10],
    }
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== 判分汇总 =====")
    print(f"总条数 {len(results)} | 已判 {len(scored)} | 挂起 {len(pending)} | 失败 {len(errs)}")
    print(f"总准确率 {summary['accuracy_overall']} | keyword {summary['accuracy_keyword']} ({len(kw)}条) | llm {summary['accuracy_llm']} ({len(lm)}条)")
    for c, a in summary["accuracy_by_category"].items():
        print(f"  {c}: {a}")
    if llm_jobs or cache_hits:
        print(f"裁判token 入{tok_in}/出{tok_out}，估算成本 ¥{judge_cost}（牌价估算，以账单为准）")
    print(f"得分明细 -> {out_path}\n汇总 -> {sum_path}")
    if errs:
        print("警告：存在判分失败条目，详见 summary.errors"); sys.exit(2)


if __name__ == "__main__":
    main()
