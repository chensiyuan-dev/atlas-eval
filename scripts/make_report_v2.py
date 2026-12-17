# -*- coding: utf-8 -*-
"""从 matrix_summary.json + recommendation.json 生成 docs/report_v2.md。"""
import argparse
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else "-"


def money(x, nd=4):
    return f"¥{x:.{nd}f}" if isinstance(x, (int, float)) else "-"


def ms(x):
    return f"{x:.0f} ms" if isinstance(x, (int, float)) else "-"


def sec(x):
    return f"{x:.1f} s" if isinstance(x, (int, float)) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "outputs", "matrix", "run_20261217"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "report_v2.md"))
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    summary = load_json(os.path.join(run_dir, "matrix_summary.json"))
    rec_path = os.path.join(run_dir, "recommendation.json")
    rec = load_json(rec_path) if os.path.exists(rec_path) else None
    cfg = load_json(os.path.join(run_dir, "config_snapshot.json")) if os.path.exists(os.path.join(run_dir, "config_snapshot.json")) else {}

    models = summary["models"]
    preferred = ["qwen25-05b", "qwen25-15b-awq", "qwen25-3b-awq", "qwen25-7b-awq", "deepseek-chat"]
    order = [k for k in preferred if k in models] + sorted([k for k in models if k not in preferred])

    L = []
    L.append("# 报告 v2：5 个模型 × 3 套任务集的「质量—成本—延迟」选型基线")
    L.append("")
    L.append(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')} ｜ 数据：`outputs/matrix/run_20261217/matrix_summary.json`")
    L.append("")
    L.append("## 一、这轮要回答什么")
    L.append("")
    L.append("W3 接入 5 个模型跑同一套任务集，W4 把「质量—成本—延迟」变成可执行的推荐逻辑 v0。核心问题：**同一个客服/文案/代码修复任务，哪个模型够用且最便宜？**")
    L.append("")
    L.append("- 5 个模型：Qwen2.5-0.5B-Instruct、Qwen2.5-1.5B-Instruct-AWQ、Qwen2.5-3B-Instruct-AWQ、Qwen2.5-7B-Instruct-AWQ（本地 vLLM 0.11.0）与 DeepSeek-V3 API（`deepseek-chat`）")
    L.append("- 3 套任务集：客服问答 `qa_v1` 200 条、商品文案 `copywriting_v1` 100 条、代码修复 `codefix_v1` 100 条")
    L.append("- 规模：400 条/模型 × 5 模型 = **2000 次推理**；同一个任务集所有模型使用同一输入与同一套判分")
    L.append("- 推理口径：temperature=0、seed=42；max_tokens 分别为 512 / 256 / 512；本地模型单卡 RTX 6000D 84GB（vLLM 批量离线推理），API 模型并发 4")
    L.append("- 显存记录：vLLM 下记录 `nvidia-smi` 整卡占用；vLLM V1 在独立 EngineCore 子进程执行，主进程 PyTorch 峰值取不到（详见第三节）。vLLM 会按 `gpu_memory_utilization` 预分配 KV cache，因此表中是**预留占用**，不是理论最低显存")
    L.append("")
    L.append("## 二、总览：质量、速度、成本")
    L.append("")
    L.append("| 模型 | QA 总体 | QA 规则子集(42) | QA 裁判子集(158) | 商品文案(100) | 代码修复(100) | 加权准确率(400) | 推理总耗时 | 单条推理成本 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in order:
        m = models[k]
        ts = m.get("tasksets", {})
        qa = ts.get("qa_v1", {})
        cw = ts.get("copywriting_v1", {})
        cf = ts.get("codefix_v1", {})
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            m.get("display_name", k),
            pct(qa.get("accuracy")), pct(qa.get("accuracy_keyword")), pct(qa.get("accuracy_llm")),
            pct(cw.get("accuracy")), pct(cf.get("accuracy")),
            pct(m.get("weighted_accuracy")),
            sec(m.get("total_infer_seconds")),
            money(m.get("avg_cost_per_item_yuan"), 5),
        ))
    L.append("")
    L.append("> 单条推理成本：本地模型按「GPU 时租价 × 任务推理秒数 ÷ 条数」估算，API 模型按 token 牌价估算；不含模型下载、装环境、人工与判分（QA 裁判成本见下）。")
    L.append("")

    # memory / load
    L.append("## 三、W3 验收：显存占用与加载耗时")
    L.append("")
    L.append("| 模型 | 加载耗时 | vLLM 预留显存（nvidia-smi） | PyTorch 峰值 allocated | 量化 |")
    L.append("|---|---:|---:|---:|---|")
    for k in order:
        m = models[k]
        if m.get("provider") != "vllm":
            L.append(f"| {m.get('display_name', k)} | - | -（云端 API） | - | {m.get('quant', '-')} |")
            continue
        ms_path = os.path.join(run_dir, k, "model_summary.json")
        msj = load_json(ms_path) if os.path.exists(ms_path) else {}
        mem = msj.get("gpu_memory_after_load") or {}
        used = mem.get("nvidia_smi_used_mb")
        total = mem.get("gpu_total_mb")
        peak = mem.get("torch_peak_allocated_mb")
        mem_s = f"{used:.0f} / {total:.0f} MB" if isinstance(used, (int, float)) and isinstance(total, (int, float)) else "-"
        peak_s = f"{peak:.0f} MB" if isinstance(peak, (int, float)) and peak > 0 else "-"
        L.append(f"| {m.get('display_name', k)} | {sec(msj.get('load_seconds'))} | {mem_s} | {peak_s} | {m.get('quant', '-')} |")
    L.append("")
    L.append("口径：表中显存为 `gpu_memory_utilization` 配置下的 vLLM 预留显存（0.5B/1.5B：0.12；3B：0.15；7B：0.20），仅作横向记录，不代表最小可运行显存。vLLM V1 在独立的 EngineCore 子进程中执行模型，主进程的 `torch.cuda.max_memory_allocated()` 取不到子进程峰值（记录为 0），因此表中 PyTorch 峰值标为“-”，以 `nvidia-smi` 的整卡占用为准。")
    L.append("")

    # recommendation
    if rec:
        L.append("## 四、W4 验收：推荐逻辑 v0 的三个场景结论")
        L.append("")
        L.append("推荐规则：先过「质量阈值 / 单条成本上限 / 平均耗时上限」硬门槛，再在合格模型里按 `cheapest`（够用且最便宜）或 `highest_quality`（质量优先）选择；无模型达标时明确标记，不硬推。")
        L.append("")
        L.append("| 场景 | 任务集 | 门槛（质量 / 单条成本 / 耗时） | 状态 | 推荐模型 | 质量 | 单条成本 | 平均耗时 |")
        L.append("|---|---|---|---|---|---:|---:|---:|")
        for key, sc in rec.get("scenarios", {}).items():
            c = sc["chosen"]
            th = sc["thresholds"]
            L.append("| {} | {} | ≥{} / ≤{} / ≤{} | `{}` | **{}** | {} | {} | {} |".format(
                sc.get("title", key), sc.get("primary_taskset"),
                pct(th.get("min_quality")), money(th.get("max_cost_per_item_yuan"), 4), ms(th.get("max_avg_latency_ms")),
                sc.get("status"), c.get("display_name", c.get("model_key")),
                pct(c.get("quality")), money(c.get("cost_per_item_yuan"), 5), ms(c.get("avg_ms_per_item")),
            ))
        L.append("")
        for key, sc in rec.get("scenarios", {}).items():
            c = sc["chosen"]
            L.append(f"- **{sc.get('title', key)}**：选 **{c.get('display_name', c.get('model_key'))}**（质量 {pct(c.get('quality'))}，单条 {money(c.get('cost_per_item_yuan'), 5)}，平均 {ms(c.get('avg_ms_per_item'))}）。{sc.get('reason', '')}")
        L.append("")
        L.append("> 阈值是业务可调参数，先验设定、不是从结果反推；真实结果不达标时推荐逻辑会明确输出 `below_quality_threshold` / `no_feasible_model`，避免把不够用的模型硬推上线。")
        L.append("")

    # sensitivity analysis
    def pick(taskset, min_q, max_cost, max_lat, strategy="cheapest"):
        cand = []
        for k in order:
            ts = models[k].get("tasksets", {}).get(taskset, {})
            q, c, l = ts.get("accuracy"), ts.get("cost_per_item_yuan"), ts.get("avg_ms_per_item")
            if q is None:
                continue
            if q < min_q:
                continue
            if max_cost is not None and (c is None or c > max_cost):
                continue
            if max_lat is not None and (l is None or l > max_lat):
                continue
            cand.append((k, q, c, l))
        if not cand:
            return None, []
        if strategy == "highest_quality":
            cand.sort(key=lambda x: (-x[1], x[2] if x[2] is not None else 9e9))
        else:
            cand.sort(key=lambda x: (x[2] if x[2] is not None else 9e9, -x[1]))
        return cand[0], cand

    L.append("## 五、敏感性：质量门槛一变，结论怎么变")
    L.append("")
    L.append("官方推荐用 `configs/recommendation_v0.json` 的先验门槛；下面只做敏感性演示，回答「如果业务愿意放宽质量底线，会不会选更便宜的本地模型」。")
    L.append("")
    sens = [
        ("FAQ 质量线降到 35%（人工复核兜底），成本≤¥0.005、耗时≤5000ms，按 cheapest", "qa_v1", 0.35, 0.005, 5000, "cheapest"),
        ("商品文案质量线降到 40%，成本≤¥0.01、耗时≤3000ms，按 cheapest", "copywriting_v1", 0.40, 0.01, 3000, "cheapest"),
        ("代码修复质量线降到 65%，成本≤¥0.02、耗时≤5000ms，按 highest_quality", "codefix_v1", 0.65, 0.02, 5000, "highest_quality"),
    ]
    for label, ts_name, mq, mc, ml, strat in sens:
        best, cand = pick(ts_name, mq, mc, ml, strat)
        names = "、".join(models[k].get("display_name", k) for k, *_ in cand) or "无"
        if best:
            bk, bq, bc, bl = best
            L.append(f"- **{label}**：达标模型 {names}；选出 **{models[bk].get('display_name', bk)}**（质量 {pct(bq)}、单条 {money(bc, 5)}、平均 {ms(bl)}）。")
        else:
            L.append(f"- **{label}**：没有模型过线。")
    L.append("")
    L.append("> 敏感性说明：质量门槛是业务容忍度，不是模型能力本身。50%/65%/70% 的先验门槛下本地 7B AWQ 全不过线；把 FAQ 质量线放宽到 35% 或文案放宽到 40% 时，7B AWQ 就会成为「够用且最便宜」的选择。")
    L.append("")

    # QA categories
    cats = ["物流查询", "退款售后", "账户问题", "商品咨询", "投诉情绪", "优惠活动"]
    L.append("## 六、QA 六类题表现（找弱项）")
    L.append("")
    L.append("| 模型 | " + " | ".join(cats) + " |")
    L.append("|---|" + "---:|" * len(cats))
    for k in order:
        p = os.path.join(run_dir, k, "qa_v1_score_summary.json")
        if not os.path.exists(p):
            continue
        s = load_json(p)
        by = s.get("accuracy_by_category", {})
        L.append("| {} | ".format(models[k].get("display_name", k)) + " | ".join(pct(by.get(c)) for c in cats) + " |")
    L.append("")
    L.append("## 七、结论与边界")
    L.append("")
    L.append("- **三场景推荐**：按当前先验门槛，三个场景唯一过线的都是 DeepSeek-V3 API（FAQ 74.0%、文案 92.0%、代码 92.0%）；本地四档 Qwen2.5 全部未达到质量线，所以本轮还不能得出“本地 7B 可替代 API”的选型结论，本地最接近的是 7B AWQ（37.0%/43.0%/68.0%）。")
    L.append("- **本地梯队**：7B AWQ 在三项均为本地最高（QA 37.0%、文案 43.0%、代码 68.0%），3B AWQ 次之（26.5% / 25.0% / 60.0%），0.5B/1.5B 在 QA 与文案上基本不可用（QA 14.5% / 15.0%，文案 5.0% / 2.0%）。")
    L.append("- **成本视角**：7B AWQ 单条推理估算成本为 QA ¥0.00009、文案 ¥0.00007、代码 ¥0.00005，约为 DeepSeek API 的 1/35、1/12、1/8；但质量不过线时这个差价买不到可上线的效果。若业务愿意以人工复核兜底并接受更低质量底线，7B AWQ 是 FAQ/文案预算优先的备选（见第五节敏感性分析）。")
    L.append("- 本报告只是一次 5 模型 × 3 任务集基线：不是全面选型结论；没有覆盖多轮对话、长上下文、RAG、函数调用、线上 P95 延迟、A/B 人工评测。")
    L.append("- 口径与局限：本地模型平均耗时是离线 vLLM 批处理按条摊薄（不是在线延迟）；API 平均耗时是并发 4 下的端到端均值；均非线上 P95。单次运行、单一 seed=42、单次 LLM 裁判（只判 158 条 QA）；任务集、提示词与阈值均自建；显存为 vLLM 预留值而非最小可运行显存；成本不含模型下载、环境安装、人工与判分。")
    L.append("- 与原计划的差异：原计划 5 模型含 14B-AWQ 与 InternLM2.5-7B、计划写 3000 次推理；本次因 AutoDL 余额与 ModelScope 下载带宽限制，改为 0.5B/1.5B/3B/7B-AWQ + DeepSeek API 的尺寸梯度，共 400×5=2000 次推理。")
    L.append("- 复现：`configs/models.json`、`configs/recommendation_v0.json`、`scripts/run_matrix.py`、`scripts/score_matrix.py`、`scripts/recommend.py`、`scripts/make_report_v2.py`；原始输出在 `outputs/matrix/run_20261217/`。")
    L.append("")

    out = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    main()