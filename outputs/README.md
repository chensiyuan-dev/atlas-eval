# outputs

- `qwen7b_answers_v0.jsonl`：50 条客服问答的模型回答（W2 产出）
  - 模型：Qwen/Qwen2.5-7B-Instruct（bf16）
  - 推理：vLLM 0.11.0 离线批处理，temperature=0，max_tokens=512，max_model_len=4096，enforce_eager=True
  - 硬件：RTX 4090D 24GB（AutoDL 西北B区 616 机），2026-12-12
  - 生成耗时：6.8s（50 条，约 8 it/s）；单次租卡成本约 ¥1.75（含装环境与下载模型）
  - 字段：data/qa_v0.jsonl 原六字段（id/category/input/expected/judge/keywords）+ output
  - 判分方式见 docs/taskset_design.md；W3 判分脚本以本文件为输入
