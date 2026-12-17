#!/usr/bin/env python3
"""图 1：分类别准确率横向柱状图（W4 第一份评测报告配套图）。

只依赖 Python 标准库，直接输出 SVG（纯文本：GitHub、浏览器都能直接渲染，
也方便入库）。数据来自 scores.jsonl。

用法（仓库根目录）：
  python scripts/plot_category_accuracy.py \
      --scores outputs/run_20261214_131347/scores.jsonl \
      --out docs/assets/report_v1_category_accuracy.svg
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

W, H = 880, 470
LEFT, RIGHT = 120, 820        # 绘图区左右边界
TOP, ROW_H, BAR_H = 76, 44, 26
MAXV = 0.60                    # x 轴上限（60%）
FONT = "'Microsoft YaHei','PingFang SC','Noto Sans CJK SC','SimHei',sans-serif"
COLOR_BAR = "#4C78A8"
COLOR_LINE = "#E45756"


def load_stats(path):
    """返回 ({类别: {"n": 题量, "ok": 答对}}, 总题量, 总答对)。"""
    cats = defaultdict(lambda: {"n": 0, "ok": 0})
    total_n = total_ok = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            c = cats[row["category"]]
            c["n"] += 1
            c["ok"] += int(row["score"])
            total_n += 1
            total_ok += int(row["score"])
    return cats, total_n, total_ok


def build_svg(cats, total_n, total_ok, title):
    rows = sorted(cats.items(), key=lambda kv: (-kv[1]["ok"] / kv[1]["n"], kv[0]))
    plot_w = RIGHT - LEFT
    plot_bottom = TOP + len(rows) * ROW_H

    def x_of(v):
        return LEFT + v / MAXV * plot_w

    out = []
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
    out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    out.append(f'<text x="{(LEFT+RIGHT)/2:.0f}" y="30" text-anchor="middle" font-size="20" font-weight="bold" fill="#1a1a1a">{escape(title)}</text>')

    # 网格线与 x 轴刻度
    for i in range(7):
        t = i * 0.10
        x = x_of(t)
        out.append(f'<line x1="{x:.1f}" y1="{TOP-8}" x2="{x:.1f}" y2="{plot_bottom}" stroke="#E5E5E5" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{plot_bottom+20}" text-anchor="middle" font-size="12" fill="#333333">{int(round(t*100))}%</text>')
    out.append(f'<line x1="{LEFT}" y1="{plot_bottom}" x2="{RIGHT}" y2="{plot_bottom}" stroke="#999999" stroke-width="1.2"/>')
    out.append(f'<text x="{(LEFT+RIGHT)/2:.0f}" y="{plot_bottom+42}" text-anchor="middle" font-size="13" fill="#333333">准确率</text>')

    # 柱条、类别名、数值标签
    for i, (name, v) in enumerate(rows):
        acc = v["ok"] / v["n"]
        yc = TOP + i * ROW_H + ROW_H / 2
        bar_w = acc / MAXV * plot_w
        out.append(f'<rect x="{LEFT}" y="{yc-BAR_H/2:.0f}" width="{bar_w:.1f}" height="{BAR_H}" fill="{COLOR_BAR}"/>')
        out.append(f'<text x="{LEFT-10}" y="{yc+5:.0f}" text-anchor="end" font-size="14" fill="#1a1a1a">{escape(name)}</text>')
        out.append(f'<text x="{LEFT+bar_w+8:.1f}" y="{yc+4:.0f}" font-size="12.5" fill="#333333">{acc*100:.1f}%（{v["ok"]}/{v["n"]}）</text>')

    # 总体基线
    overall = total_ok / total_n
    ox = x_of(overall)
    out.append(f'<line x1="{ox:.1f}" y1="{TOP-8}" x2="{ox:.1f}" y2="{plot_bottom}" stroke="{COLOR_LINE}" stroke-width="1.6" stroke-dasharray="6 5"/>')
    out.append(f'<text x="{ox+8:.1f}" y="{TOP-16}" font-size="12.5" fill="{COLOR_LINE}">总体 {overall*100:.1f}%（{total_ok}/{total_n}）</text>')

    # 页脚
    foot = ("数据：outputs/run_20261214_131347/scores.jsonl（200 条，已判 200/200）　"
            "判分：keyword 规则 42 条 + DeepSeek 裁判 158 条　脚本：scripts/plot_category_accuracy.py")
    out.append(f'<text x="14" y="{H-8}" font-size="10.5" fill="#777777">{escape(foot)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description="画分类别准确率图（SVG）")
    parser.add_argument("--scores", default="outputs/run_20261214_131347/scores.jsonl")
    parser.add_argument("--out", default="docs/assets/report_v1_category_accuracy.svg")
    parser.add_argument("--title", default="Qwen2.5-7B-Instruct 分类别准确率（200 条客服问答）")
    args = parser.parse_args()

    cats, total_n, total_ok = load_stats(args.scores)
    svg = build_svg(cats, total_n, total_ok, args.title)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    print(f"saved: {out} ({len(svg.encode('utf-8'))} bytes)")
    print(f"overall: {total_ok}/{total_n} = {total_ok/total_n:.4f}")
    for k, v in sorted(cats.items(), key=lambda kv: kv[1]["ok"] / kv[1]["n"]):
        print(f"  {k}: {v['ok']}/{v['n']} = {v['ok']/v['n']:.4f}")


if __name__ == "__main__":
    main()