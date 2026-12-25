"""Atlas Eval 的 CPU 路径回归测试。

设计原则（很重要）：
1. 不碰 GPU、不调 API —— 有 DEEPSEEK_API_KEY 也不调，全程只用已有产物。
2. 只依赖 Python 标准库，pytest 只是收集器；没有 pytest 也能直接跑：
       python tests/test_pipeline.py
3. 断言写在"项目承诺"上：零依赖可跑、任务集条数、失败聚类可重跑、推荐结果结构、仓库无明文密钥。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RUN_DIR = ROOT / "outputs" / "matrix" / "run_20261217"

# 这些脚本必须能在没有 GPU / 没装 vllm 的机器上跑起来
CPU_SCRIPTS = [
    "atlas_cli.py",
    "run_eval.py",
    "score.py",
    "score_matrix.py",
    "score_copywriting.py",
    "score_codefix.py",
    "recommend.py",
    "make_report_v2.py",
    "cluster_failures.py",
    "plot_category_accuracy.py",
    "plot_cost_latency.py",
]
GPU_SCRIPTS = ["run_matrix.py", "run_batch.py"]

TASKSETS = {
    "qa_v1.jsonl": 200,
    "copywriting_v1.jsonl": 100,
    "codefix_v1.jsonl": 100,
}


def _run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("DEEPSEEK_API_KEY", None)  # 保证测试不会误用真 key
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=300,
        **kwargs,
    )


def _norm(text: str) -> str:
    """统一换行符：Windows 检出是 CRLF，脚本输出是 LF，比较前必须归一化。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def test_cpu_scripts_print_help():
    """每个 CPU 脚本 --help 都能正常退出（说明没有硬依赖 GPU/API）。"""
    for name in CPU_SCRIPTS:
        path = SCRIPTS / name
        assert path.exists(), f"缺少脚本：{name}"
        proc = _run([str(path.relative_to(ROOT)), "--help"])
        assert proc.returncode == 0, f"{name} --help 失败：{proc.stderr[-800:]}"


def test_gpu_scripts_compile():
    """GPU 脚本只做语法检查，不实际导入 vllm。"""
    for name in GPU_SCRIPTS:
        path = SCRIPTS / name
        assert path.exists(), f"缺少脚本：{name}"
        proc = _run(["-m", "py_compile", str(path.relative_to(ROOT))])
        assert proc.returncode == 0, f"{name} 语法错误：{proc.stderr[-800:]}"


def test_taskset_sizes_match_readme():
    """任务集条数必须与 README/metrics_notes 里写的数字一致。"""
    for filename, expected in TASKSETS.items():
        path = ROOT / "data" / filename
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == expected, f"{filename} 应为 {expected} 条，实际 {len(lines)} 条"
        json.loads(lines[0])  # 每条都应该是合法 JSON，这里抽查第一条


def test_failure_clustering_is_reproducible():
    """失败聚类重跑结果必须与入库版本逐字一致（内容层面，忽略换行差异）。"""
    committed = ROOT / "docs" / "failure_modes.md"
    assert committed.exists(), "缺少 docs/failure_modes.md"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "failure_modes.md"
        proc = _run(
            [
                "scripts/cluster_failures.py",
                "--run-dir",
                str(RUN_DIR.relative_to(ROOT)),
                "--out",
                str(out),
            ]
        )
        assert proc.returncode == 0, f"脚本失败：{proc.stderr[-800:]}"
        assert _norm(out.read_text(encoding="utf-8")) == _norm(committed.read_text(encoding="utf-8")), (
            "重跑结果与 docs/failure_modes.md 不一致：结论不再可复现，请检查数据或脚本改动"
        )


def test_recommendation_has_three_scenarios():
    """入库的推荐结果结构完整：三个场景齐全，每个场景都给出结论与理由。"""
    path = RUN_DIR / "recommendation.json"
    assert path.exists(), "缺少 outputs/matrix/run_20261217/recommendation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("version", "scenarios"):
        assert key in data, f"recommendation.json 缺少字段 {key}"

    scenarios = data["scenarios"]
    expected = {"faq_budget", "copywriting_balanced", "codefix_quality"}
    assert set(scenarios) == expected, f"场景应为 {sorted(expected)}，实际 {sorted(scenarios)}"

    tasksets = set()
    for name, sc in scenarios.items():
        for field in ("title", "primary_taskset", "thresholds", "strategy", "status", "reason", "candidates"):
            assert field in sc, f"场景 {name} 缺少字段 {field}"
        tasksets.add(sc["primary_taskset"])
        # 过线就一定有 chosen，且选中的模型必须在候选里
        if sc["status"] == "ok":
            assert sc["chosen"], f"场景 {name} 状态为 ok 但没有 chosen"
            assert sc["chosen"]["model_key"] in {c["model_key"] for c in sc["candidates"]}

    assert tasksets == {"qa_v1", "copywriting_v1", "codefix_v1"}, f"三场景没覆盖三套任务集：{tasksets}"


def test_no_plaintext_secrets():
    """仓库里不允许出现形如 sk-xxxx 的明文密钥（README 里的占位符除外）。"""
    pattern = re.compile(r"sk-[A-Za-z0-9]{20,}")
    offenders = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in {".git", "__pycache__", ".venv"} for part in rel.parts):
            continue
        if path.suffix.lower() not in {".py", ".md", ".json", ".jsonl", ".yml", ".yaml", ".txt"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if pattern.search(text):
            offenders.append(str(rel))
    assert not offenders, "发现疑似明文密钥：" + ", ".join(offenders)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[ERROR] {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    sys.exit(1 if failed else 0)