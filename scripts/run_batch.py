# W2-4 批量推理脚本：vLLM 离线批处理 Qwen2.5-7B-Instruct
# 用法：python run_batch.py
# 输入：/root/autodl-tmp/qa_v0.jsonl（仓库 data/qa_v0.jsonl，50 条）
# 输出：/root/autodl-tmp/qwen7b_answers.jsonl（原字段 + output）
import json
import time

from vllm import LLM, SamplingParams

DATA = "/root/autodl-tmp/qa_v0.jsonl"
OUT = "/root/autodl-tmp/qwen7b_answers.jsonl"
MODEL = "/root/autodl-tmp/Qwen2.5-7B-Instruct"

rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
print(f"loaded {len(rows)} items")

# enforce_eager=True 跳过 torch.compile，省 1-2 分钟编译时间（50 条推理量小，划算）
# max_model_len=4096 限制 KV cache，24GB 显存稳够
llm = LLM(
    model=MODEL,
    gpu_memory_utilization=0.90,
    max_model_len=4096,
    enforce_eager=True,
)
sp = SamplingParams(temperature=0.0, max_tokens=512)
msgs = [[{"role": "user", "content": r["input"]}] for r in rows]

t0 = time.time()
outs = llm.chat(msgs, sp)
dt = time.time() - t0

with open(OUT, "w", encoding="utf-8") as f:
    for r, o in zip(rows, outs):
        rec = dict(r)
        rec["output"] = o.outputs[0].text
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"DONE {len(rows)} items in {dt:.1f}s -> {OUT}")
