# -*- coding: utf-8 -*-
"""2027-02 W3：统一推理接口（一条配置切换模型）。

配置在 configs/models.json：
  - provider=vllm：本地 vLLM 批量推理（7B / 7B-AWQ / 14B-AWQ / InternLM2.5-7B）
  - provider=api ：OpenAI 兼容 API（DeepSeek deepseek-chat 对照）

设计目标：
  - 同一个脚本、同一套 taskset 配置；只改 --model（或配置里的 model_path）就能切换模型；
  - 每个模型 × 任务集输出 answers.jsonl + metrics.json（延迟、吞吐、显存、token/成本）；
  - 不负责判分：判分由 scripts/score_matrix.py 调用各任务集的判分器完成。

用法示例：
  python scripts/run_matrix.py --dry-run
  python scripts/run_matrix.py --run-dir outputs/matrix/run_20261217 --model deepseek-chat
  python scripts/run_matrix.py --run-dir /root/autodl-tmp/atlas_matrix --model qwen25-7b-awq --gpu-price 1.98
  python scripts/run_matrix.py --run-dir /root/autodl-tmp/atlas_matrix --all-models --gpu-price 1.98
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "models.json")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def make_answer_record(row, taskset_name, output, extra=None):
    if taskset_name == "qa_v1":
        rec = {k: row.get(k) for k in ("id", "category", "input", "expected", "judge", "keywords")}
    else:
        rec = {k: row.get(k) for k in ("id", "category")}
    rec["output"] = output
    if extra:
        rec.update(extra)
    return rec


def gpu_memory_snapshot(torch):
    """同时记录 nvidia-smi 的整卡占用与 PyTorch 峰值显存（MB）。"""
    snap = {
        "torch_peak_allocated_mb": None,
        "torch_reserved_mb": None,
        "nvidia_smi_used_mb": None,
        "gpu_total_mb": None,
    }
    try:
        if torch.cuda.is_available():
            snap["torch_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1048576, 1)
            snap["torch_reserved_mb"] = round(torch.cuda.memory_reserved() / 1048576, 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        used, total = [int(x.strip()) for x in out.split(",")[:2]]
        snap["nvidia_smi_used_mb"] = used
        snap["gpu_total_mb"] = total
    except Exception:
        pass
    return snap


def run_vllm_model(model_key, model_cfg, tasksets, run_dir, args, gpu_price):
    from vllm import LLM, SamplingParams  # 延迟导入：--dry-run 和 API 模型不需要 vllm
    import torch

    model_dir = os.path.join(run_dir, model_key)
    os.makedirs(model_dir, exist_ok=True)
    print(f"\n=== [{model_key}] loading vLLM model: {model_cfg['model_path']} ===", flush=True)
    t_load0 = time.time()
    llm = LLM(
        model=model_cfg["model_path"],
        gpu_memory_utilization=float(model_cfg.get("gpu_memory_utilization", 0.85)),
        max_model_len=int(model_cfg.get("max_model_len", 4096)),
        enforce_eager=True,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    load_seconds = round(time.time() - t_load0, 2)
    mem_after_load = gpu_memory_snapshot(torch)
    print(f"[{model_key}] loaded in {load_seconds}s, mem={mem_after_load}", flush=True)

    summary = {
        "model_key": model_key,
        "display_name": model_cfg.get("display_name", model_key),
        "provider": "vllm",
        "family": model_cfg.get("family"),
        "params_b": model_cfg.get("params_b"),
        "quant": model_cfg.get("quant"),
        "model_path": model_cfg["model_path"],
        "gpu_price_yuan_per_hour": gpu_price,
        "load_seconds": load_seconds,
        "gpu_memory_after_load": mem_after_load,
        "tasksets": {},
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    for ts_name in tasksets:
        ts = tasksets[ts_name]
        rows = load_jsonl(os.path.join(ROOT, ts["path"]) if not os.path.isabs(ts["path"]) else ts["path"])
        if args.limit:
            rows = rows[: args.limit]
        msgs = [[{"role": "user", "content": r["input"]}] for r in rows]
        sp = SamplingParams(temperature=0.0, max_tokens=int(ts["max_tokens"]), seed=int(args.seed))
        print(f"[{model_key}] generating {ts_name}: {len(rows)} items, max_tokens={ts['max_tokens']} ...", flush=True)
        t0 = time.time()
        outs = llm.chat(msgs, sp)
        infer_seconds = round(time.time() - t0, 2)
        mem_after_infer = gpu_memory_snapshot(torch)
        ans_rows = []
        for r, o in zip(rows, outs):
            text = o.outputs[0].text if o.outputs else ""
            ans_rows.append(make_answer_record(r, ts_name, text))
        ans_path = os.path.join(model_dir, f"{ts_name}_answers.jsonl")
        write_jsonl(ans_path, ans_rows)
        n = len(rows)
        metrics = {
            "model_key": model_key,
            "taskset": ts_name,
            "n_items": n,
            "max_tokens": int(ts["max_tokens"]),
            "temperature": 0.0,
            "seed": int(args.seed),
            "infer_seconds": infer_seconds,
            "avg_ms_per_item": round(infer_seconds * 1000 / n, 1) if n else None,
            "items_per_second": round(n / infer_seconds, 3) if infer_seconds > 0 else None,
            "gpu_price_yuan_per_hour": gpu_price,
            "gpu_cost_infer_est_yuan": round(gpu_price * infer_seconds / 3600, 4) if gpu_price else None,
            "gpu_cost_infer_plus_load_est_yuan": round(gpu_price * (infer_seconds + load_seconds) / 3600, 4) if gpu_price else None,
            "load_seconds": load_seconds,
            "gpu_memory": {"after_load": mem_after_load, "after_infer": mem_after_infer},
            "answers_path": ans_path,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        write_json(os.path.join(model_dir, f"{ts_name}_metrics.json"), metrics)
        summary["tasksets"][ts_name] = {
            "n_items": n,
            "infer_seconds": infer_seconds,
            "avg_ms_per_item": metrics["avg_ms_per_item"],
            "gpu_memory_after_infer": mem_after_infer,
        }
        print(f"[{model_key}] {ts_name} done in {infer_seconds}s ({metrics['avg_ms_per_item']} ms/item)", flush=True)

    write_json(os.path.join(model_dir, "model_summary.json"), summary)
    print(f"[{model_key}] summary -> {os.path.join(model_dir, 'model_summary.json')}", flush=True)
    return summary


def call_api_once(prompt, api_cfg, max_tokens, timeout=90):
    api_key = os.environ.get(api_cfg.get("api_key_env", "DEEPSEEK_API_KEY"), "")
    if not api_key:
        raise RuntimeError(f"缺少环境变量 {api_cfg.get('api_key_env', 'DEEPSEEK_API_KEY')}")
    body = json.dumps({
        "model": api_cfg["api_model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        api_cfg["base_url"].rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"].get("content") or ""
    usage = data.get("usage", {}) or {}
    return content, {
        "in": int(usage.get("prompt_tokens", 0)),
        "out": int(usage.get("completion_tokens", 0)),
    }


def call_api_with_retry(prompt, api_cfg, max_tokens, retries=3, timeout=90):
    last = None
    t0 = time.time()
    for attempt in range(retries):
        try:
            text, usage = call_api_once(prompt, api_cfg, max_tokens, timeout)
            return text, usage, round((time.time() - t0) * 1000, 1), None
        except Exception as e:
            last = e
            if attempt < retries - 1:
                time.sleep(2 * (2 ** attempt))
    return "", {"in": 0, "out": 0}, round((time.time() - t0) * 1000, 1), f"{type(last).__name__}: {last}"


def run_api_model(model_key, model_cfg, tasksets, run_dir, args, gpu_price_unused):
    model_dir = os.path.join(run_dir, model_key)
    os.makedirs(model_dir, exist_ok=True)
    workers = int(model_cfg.get("workers", 4))
    price_in = float(model_cfg.get("price_in_yuan_per_m", 2.0))
    price_out = float(model_cfg.get("price_out_yuan_per_m", 8.0))
    summary = {
        "model_key": model_key,
        "display_name": model_cfg.get("display_name", model_key),
        "provider": "api",
        "family": model_cfg.get("family"),
        "params_b": model_cfg.get("params_b"),
        "quant": model_cfg.get("quant"),
        "api_model": model_cfg["api_model"],
        "base_url": model_cfg["base_url"],
        "price_in_yuan_per_m": price_in,
        "price_out_yuan_per_m": price_out,
        "workers": workers,
        "tasksets": {},
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    for ts_name in tasksets:
        ts = tasksets[ts_name]
        rows = load_jsonl(os.path.join(ROOT, ts["path"]) if not os.path.isabs(ts["path"]) else ts["path"])
        if args.limit:
            rows = rows[: args.limit]
        print(f"[{model_key}] API generating {ts_name}: {len(rows)} items, max_tokens={ts['max_tokens']} ...", flush=True)

        def work(r):
            text, usage, lat_ms, err = call_api_with_retry(r["input"], model_cfg, int(ts["max_tokens"]))
            return r, text, usage, lat_ms, err

        t0 = time.time()
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(work, rows))
        wall = round(time.time() - t0, 2)
        ans_rows = []
        tok_in = tok_out = 0
        errors = 0
        latencies = []
        for r, text, usage, lat_ms, err in results:
            tok_in += usage.get("in", 0)
            tok_out += usage.get("out", 0)
            latencies.append(lat_ms)
            if err:
                errors += 1
            extra = {"latency_ms": lat_ms}
            if err:
                extra["error"] = err
            ans_rows.append(make_answer_record(r, ts_name, text, extra))
        ans_path = os.path.join(model_dir, f"{ts_name}_answers.jsonl")
        write_jsonl(ans_path, ans_rows)
        n = len(rows)
        cost = round(tok_in / 1e6 * price_in + tok_out / 1e6 * price_out, 4)
        metrics = {
            "model_key": model_key,
            "taskset": ts_name,
            "n_items": n,
            "max_tokens": int(ts["max_tokens"]),
            "temperature": 0.0,
            "workers": workers,
            "wall_seconds": wall,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "cost_est_yuan": cost,
            "cost_per_item_yuan": round(cost / n, 6) if n else None,
            "errors": errors,
            "answers_path": ans_path,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        write_json(os.path.join(model_dir, f"{ts_name}_metrics.json"), metrics)
        summary["tasksets"][ts_name] = {
            "n_items": n,
            "wall_seconds": wall,
            "avg_latency_ms": metrics["avg_latency_ms"],
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "cost_est_yuan": cost,
            "errors": errors,
        }
        print(f"[{model_key}] {ts_name} done in {wall}s, tokens {tok_in}/{tok_out}, cost ¥{cost}", flush=True)

    write_json(os.path.join(model_dir, "model_summary.json"), summary)
    print(f"[{model_key}] summary -> {os.path.join(model_dir, 'model_summary.json')}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Atlas 统一推理接口（5 模型 × 3 任务集）")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--model", default=None, help="模型 key，如 qwen25-7b-awq、deepseek-chat")
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--tasksets", default=None, help="逗号分隔，默认全部：qa_v1,copywriting_v1,codefix_v1")
    ap.add_argument("--run-dir", default=None, help="本次运行目录，默认 outputs/matrix/run_<时间戳>")
    ap.add_argument("--gpu-price", type=float, default=None, help="租卡时租价 元/小时（覆盖配置）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟测试）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    if args.seed is None:
        args.seed = int(cfg.get("seed", 42))
    gpu_price = args.gpu_price if args.gpu_price is not None else cfg.get("gpu_price_yuan_per_hour")
    tasksets_all = cfg["tasksets"]
    if args.tasksets:
        want = [x.strip() for x in args.tasksets.split(",") if x.strip()]
        bad = [x for x in want if x not in tasksets_all]
        if bad:
            print("未知 taskset:", bad); sys.exit(1)
        tasksets = {k: tasksets_all[k] for k in want}
    else:
        tasksets = dict(tasksets_all)

    if args.all_models:
        model_keys = list(cfg["models"].keys())
    elif args.model:
        if args.model not in cfg["models"]:
            print("未知模型:", args.model, "可选:", list(cfg["models"].keys())); sys.exit(1)
        model_keys = [args.model]
    else:
        print("请指定 --model 或 --all-models。可选模型:", list(cfg["models"].keys())); sys.exit(1)

    run_dir = args.run_dir or os.path.join(ROOT, "outputs", "matrix", "run_" + time.strftime("%Y%m%d_%H%M%S"))
    if args.dry_run:
        print("DRY RUN")
        print("config:", args.config)
        print("run_dir:", run_dir)
        print("gpu_price:", gpu_price)
        print("tasksets:", {k: (v["path"], v["max_tokens"]) for k, v in tasksets.items()})
        print("models:")
        for k in model_keys:
            m = cfg["models"][k]
            print(f"  - {k}: provider={m['provider']}, display={m.get('display_name')}, path/model={m.get('model_path') or m.get('api_model')}")
        return

    os.makedirs(run_dir, exist_ok=True)
    # 保存本次配置快照，方便复现（不写 API key）
    write_json(os.path.join(run_dir, "config_snapshot.json"), cfg)

    for i, k in enumerate(model_keys):
        m = cfg["models"][k]
        if m["provider"] == "vllm":
            # 多模型顺序跑时，每个模型单独进程更干净；但同进程顺序加载也可行。
            if len(model_keys) > 1 and i > 0:
                # 已在本进程持有上一个 LLM 显存，使用子进程隔离由 shell 调用更稳；这里直接提示并退出。
                print("多模型顺序跑建议每个模型单独一次调用（避免显存残留）。")
                sys.exit(2)
            run_vllm_model(k, m, tasksets, run_dir, args, gpu_price)
        elif m["provider"] == "api":
            run_api_model(k, m, tasksets, run_dir, args, gpu_price)
        else:
            print("未知 provider:", m["provider"]); sys.exit(1)


if __name__ == "__main__":
    main()