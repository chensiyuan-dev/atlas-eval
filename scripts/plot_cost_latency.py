#!/usr/bin/env python3
"""图 2：单次评测成本与耗时拆解（2027-01 W2 配套图）。

只依赖 Python 标准库，直接读 metrics.json 输出 SVG，保证图上每个数字都能由脚本复算。
注意：当前只有一个模型（基线），所以这里画的是「构成拆解」而不是模型间对比；
2027-02 接入多个模型后再做模型之间的成本/延迟对比图。

用法（仓库根目录）：
  python scripts/plot_cost_latency.py \
      --metrics outputs/run_20261214_131347/metrics.json \
      --out docs/assets/report_v1_cost_latency.svg
"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

W, H = 900, 420
LEFT, RIGHT = 40, 820
BAR_H = 44
COLOR_GPU = "#4C78A8"
COLOR_JUDGE = "#F58518"
FONT = "'Microsoft YaHei','PingFang SC','Noto Sans CJK SC','SimHei',sans-serif"


def load_numbers(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    cost = m["cost"]
    lat = m["latency"]
    n = lat["n_items"]
    gpu = cost["gpu_cost_est_yuan"]
    judge = cost["judge_cost_est_yuan"]
    total = cost["total_est_yuan"]
    wall = cost["script_wall_seconds"]
    infer = lat["infer_seconds"]
    if not all(isinstance(v, (int, float)) for v in (gpu, judge, total, wall, infer)):
        raise SystemExit("metrics.json 缺少数值字段，无法画图")
    other_time = round(wall - infer, 2)
    return {
        "n": n,
        "gpu": gpu,
        "judge": judge,
        "total": total,
        "wall": wall,
        "infer": infer,
        "other_time": other_time,
        "per_item_cost": cost.get("per_item_est_yuan"),
        "avg_ms": lat.get("avg_ms_per_item"),
        "ips": lat.get("items_per_second"),
        "gpu_price": cost.get("gpu_price_yuan_per_hour"),
    }


def bar(x, y, w, h, color):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h}" fill="{color}"/>'


def build_svg(d):
    plot_w = RIGHT - LEFT
    gpu_share = d["gpu"] / (d["gpu"] + d["judge"])
    judge_share = d["judge"] / (d["gpu"] + d["judge"])
    infer_share = d["infer"] / d["wall"]
    other_share = d["other_time"] / d["wall"]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{(LEFT+RIGHT)/2:.0f}" y="32" text-anchor="middle" font-size="20" font-weight="bold" fill="#1a1a1a">单次评测成本与耗时拆解（Qwen2.5-7B-Instruct · 200 条）</text>',
    ]

    # ── 成本面板 ─────────────────────────────────────────────
    out.append(f'<text x="{LEFT}" y="88" font-size="15" font-weight="bold" fill="#1a1a1a">单次评测成本（估算）= ¥{d["total"]:.4f}</text>')
    out.append(f'<text x="{RIGHT}" y="88" text-anchor="end" font-size="13" fill="#555555">每条 ¥{d["per_item_cost"]:.5f}</text>')
    w_gpu = plot_w * gpu_share
    w_judge = plot_w - w_gpu
    y1 = 100
    out.append(bar(LEFT, y1, w_gpu, BAR_H, COLOR_GPU))
    out.append(bar(LEFT + w_gpu, y1, w_judge, BAR_H, COLOR_JUDGE))
    out.append(f'<text x="{LEFT + w_gpu/2:.1f}" y="{y1 + 27}" text-anchor="middle" font-size="13.5" fill="#ffffff">GPU 推理窗口 ¥{d["gpu"]:.4f}（{gpu_share*100:.1f}%）</text>')
    out.append(f'<text x="{LEFT + w_gpu + w_judge/2:.1f}" y="{y1 + 27}" text-anchor="middle" font-size="13.5" fill="#ffffff">裁判 API ¥{d["judge"]:.5f}（{judge_share*100:.1f}%）</text>')
    out.append(f'<text x="{LEFT}" y="{y1 + BAR_H + 22}" font-size="12" fill="#666666">GPU = ¥{d["gpu_price"]:.2f}/时 × {d["wall"]:.2f} s（脚本窗口，不含开机装环境）　裁判 = token × 牌价（估算）</text>')

    # 分隔线
    out.append(f'<line x1="{LEFT}" y1="198" x2="{RIGHT}" y2="198" stroke="#E5E5E5" stroke-width="1"/>')

    # ── 耗时面板 ─────────────────────────────────────────────
    out.append(f'<text x="{LEFT}" y="238" font-size="15" font-weight="bold" fill="#1a1a1a">脚本总耗时（wall time）= {d["wall"]:.2f} s</text>')
    ips = f'{d["ips"]:.2f} 条/秒' if isinstance(d.get("ips"), (int, float)) else "—"
    avg_ms = f'{d["avg_ms"]:.1f} ms/条' if isinstance(d.get("avg_ms"), (int, float)) else "—"
    out.append(f'<text x="{RIGHT}" y="238" text-anchor="end" font-size="13" fill="#555555">推理 {avg_ms} · {ips}</text>')
    w_infer = plot_w * infer_share
    w_other = plot_w - w_infer
    y2 = 250
    out.append(bar(LEFT, y2, w_infer, BAR_H, COLOR_GPU))
    out.append(bar(LEFT + w_infer, y2, w_other, BAR_H, COLOR_JUDGE))
    out.append(f'<text x="{LEFT + w_infer/2:.1f}" y="{y2 + 27}" text-anchor="middle" font-size="13.5" fill="#ffffff">推理 {d["infer"]:.2f} s（{infer_share*100:.1f}%）</text>')
    out.append(f'<text x="{LEFT + w_infer + w_other/2:.1f}" y="{y2 + 27}" text-anchor="middle" font-size="13.5" fill="#ffffff">判分等其他 {d["other_time"]:.2f} s（{other_share*100:.1f}%）</text>')
    out.append(f'<text x="{LEFT}" y="{y2 + BAR_H + 22}" font-size="12" fill="#666666">推理 = vLLM 离线批量吞吐（{d["n"]} 条，不是单条在线延迟）；判分等其他 = 脚本总耗时 − 推理耗时</text>')

    # 页脚
    out.append(f'<line x1="{LEFT}" y1="370" x2="{RIGHT}" y2="370" stroke="#E5E5E5" stroke-width="1"/>')
    foot = ("数据：outputs/run_20261214_131347/metrics.json　脚本：scripts/plot_cost_latency.py　"
            "注：当前只有 1 个模型，这是构成拆解图；模型间对比待 2027-02 接入 5 个模型后再补。")
    out.append(f'<text x="14" y="{H-10}" font-size="10.5" fill="#777777">{escape(foot)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n", {
        "gpu_share": gpu_share, "judge_share": judge_share,
        "infer_share": infer_share, "other_share": other_share,
    }


def main():
    ap = argparse.ArgumentParser(description="画单次评测成本与耗时拆解图（SVG）")
    ap.add_argument("--metrics", default="outputs/run_20261214_131347/metrics.json")
    ap.add_argument("--out", default="docs/assets/report_v1_cost_latency.svg")
    args = ap.parse_args()

    d = load_numbers(args.metrics)
    svg, s = build_svg(d)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")

    print(f"saved: {out} ({len(svg.encode('utf-8'))} bytes)")
    print(f"cost:  total={d['total']:.4f}  gpu={d['gpu']:.4f} ({s['gpu_share']*100:.1f}%)  judge={d['judge']:.5f} ({s['judge_share']*100:.1f}%)  per_item={d['per_item_cost']}")
    print(f"time:  wall={d['wall']:.2f}s  infer={d['infer']:.2f}s ({s['infer_share']*100:.1f}%)  other={d['other_time']:.2f}s ({s['other_share']*100:.1f}%)  avg={d['avg_ms']}ms/item  {d['ips']} items/s")


if __name__ == "__main__":
    main()
