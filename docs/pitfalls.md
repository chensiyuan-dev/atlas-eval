# W2 踩坑笔记（AutoDL 4090D + vLLM + Qwen2.5-7B）

日期：2026-12-12　机器：西北B区 616机　RTX 4090D 24GB　¥1.88/时
镜像：PyTorch 2.8.0 / Python 3.12(ubuntu22.04) / CUDA 12.8　驱动 595.71.05

## 坑 1：pip 阿里源下载大 wheel 超时，安装中断

- 现象：`pip install vllm==0.11.0 -i https://mirrors.aliyun.com/pypi/simple/` 下到依赖阶段抛
  `ReadTimeoutError: HTTPSConnectionPool(host='mirrors.aliyun.com', port=443): Read timed out.`
- 原因：默认超时太短（15s），大文件传输中途断流即失败；已下完的包有缓存不会重下。
- 解决：换清华源并加大超时：
  `pip install vllm==0.11.0 modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60`
- 教训：国内源不是"越有名越稳"，失败先看报错 host，换源 + --timeout 重试，别傻等。

## 坑 2：AutoDL「学术加速」已停止维护，老教程的 GitHub/HF 直连方案失效

- 现象：`source /etc/network_turbo` 后终端直接提示：
  "由于学术加速存在安全漏洞，即日起AutoDL停止维护学术加速，建议您使用三方资源：
  GitHub: https://ghproxy.com/ ；HuggingFace: https://hf-mirror.com/"
  随后 curl raw.githubusercontent.com 卡死无输出。
- 原因：加速代理下线，容器直连 GitHub raw 不通。
- 解决：用 ghfast 镜像前缀（与阿里云 ECS 上验证过的同一招）：
  `curl -o qa_v0.jsonl https://ghfast.top/https://raw.githubusercontent.com/chensiyuan-dev/atlas-eval/main/data/qa_v0.jsonl`
  50 条题库一次拉全（wc -l = 50）。
- 教训：平台能力会下线，教程里的"一行加速"命令先跑一下看提示，别假设它还在。

## 坑 3：pip 不给 vLLM 锁 transformers 上限，自动装上 5.x 直接炸

- 现象：`pip install vllm==0.11.0` 顺带装了 transformers 5.27.1，跑推理时报
  `AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended`
  （vllm/transformers_utils/tokenizer.py 第 99 行还在用 4.x 的老属性）。
- 原因：vLLM 0.11.0 只声明 transformers>=4.55.2、没封上限；transformers 5.x 删了该 API。
  `import vllm` 能过 ≠ 能跑，tokenizer 初始化才炸。
- 解决：`pip install transformers==4.57.1 -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60`
  （连带 tokenizers 降到 0.22.2、huggingface-hub 降到 0.36.2）。重跑 EXIT=0。
- 残留小警告：kernels 0.19.1 想要 huggingface-hub>=1.32.0，与降级后的 0.36.2 冲突；
  本次推理未触发该路径，先记下，W3 若报 kernels 相关错再处理。
- 教训：装推理框架后先 `pip list | grep transformers` 核对大版本；
  "import 成功" 不算验证，跑一条真推理才算。

## 本次结果（验收用）

- 50/50 条推理成功，生成耗时 6.8s（约 8 it/s），EXIT=0
- 输出：/root/autodl-tmp/qwen7b_answers.jsonl（已下载回本地项目目录，50 行、60060 字节）
- 收尾时终端有一行 `EngineCore_DP0 died unexpectedly, shutting down client`，
  出现在 DONE 之后、退出码 0，属 vLLM 0.11 关闭顺序的噪音，不影响结果
- 计费：09:30 开机 ~ 10:26 关机，约 56 分钟 × ¥1.88 ≈ ¥1.75
