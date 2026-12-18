# OSPP 选题调研（2027-03 W2）

- 调研日期：2026-12-18（Asia/Shanghai）
- 来源：[开源之夏官网](https://summer.ospp.ac.cn/) 当前可查看的 **2026 第七届** 项目列表（共 104 个）；官网尚未展示 2027 年项目，2027-03 正式申请前需按官方新列表复核一次。
- 筛选标准：① 方向属于“评测 / 推理优化”；② 能和 Atlas 已有的任务集、判分器、成本-耗时-质量指标复用；③ 单月 GPU 预算约 40 元也能先读代码、搭最小实验；④ 经验门槛对大一可接受。
- 结论：先定 **3 个候选**，按“当前匹配度 / 胜率”排序为 **KubeEdge-Ianvs > vLLM Semantic Router > 讯飞 SkillHub**；W3 写申请书时选 1 个主投，另外 2 个作为导师不回复或课题关闭时的备选。

## 候选总览

| 优先级 | 项目编号 | 课题 | 社区 / 导师 | 难度 / 周期 | 语言 | 仓库 |
|---|---|---|---|---|---|---|
| 1 | 2698a0025 | KubeEdge-Ianvs 云边 AI Infra 故障修复智能体基准 | KubeEdge / 胡时京（sjhu21@m.fudan.edu.cn） | 进阶 / 4 个月 | Python | https://github.com/kubeedge/ianvs |
| 2 | 2647b0121 | 从语义到实例：构建全栈智能 vLLM 推理路由体系 | vLLM Semantic Router / 周瑾瑜（zhoujinyu@tongji.edu.cn） | 进阶 / 4 个月 | Go、Rust（至少会 Go/Python/Rust 之一） | https://github.com/vllm-project/semantic-router |
| 3 | 26d8e0078 | 基于容器隔离的 Agent Skill 自动化评测平台 | 讯飞开源 / 陈松年（snchen5@iflytek.com） | 进阶 / 4 个月 | Java、TypeScript、Python | https://github.com/iflytek/skillhub |

> 官方项目详情页：
> - https://summer.ospp.ac.cn/org/prodetail/2698a0025?lang=zh&list=pro
> - https://summer.ospp.ac.cn/org/prodetail/2647b0121?lang=zh&list=pro
> - https://summer.ospp.ac.cn/org/prodetail/26d8e0078?lang=zh&list=pro

---

## 1. KubeEdge-Ianvs：云边 AI Infra 故障修复智能体基准（首选）

- **社区 / 导师**：KubeEdge / 胡时京（sjhu21@m.fudan.edu.cn）
- **产出要求（官方）**：在 Ianvs 中实现 Python 评测代码框架及 CLI；不少于 5 个故障场景，覆盖服务配置、模型制品、异构环境、云边状态一致性 4 类故障；每场景重复 3 次，注入/清理/回滚成功率 100%；固定模型与配置下参考智能体平均修复成功率、根因定位准确率 ≥60%，越权操作 0；从修复率、根因定位、修复时间、工具效率、操作安全、推理 SLO 六个维度输出 CSV、JSON 与 Ianvs 排行报告。
- **仓库读到的结构**：`core/testenvmanager` 管数据集与测试环境；`core/testcasecontroller/testcasecontroller.py` 读取算法配置并展开为多个 `TestCase`；`core/testcasecontroller/testcase/testcase.py` 调 `paradigm.run()`，再按 `metrics` 列表计算业务指标和系统指标；`core/storymanager` 负责排行与可视化；`examples/` 已有 `llm-agent`、`llm-edge-benchmark-suite`、`cloud-edge-collaborative-inference-for-llm` 等配置驱动示例。
- **200 字理解**：

  Ianvs 是配置驱动的 benchmark runner：测试环境管理器负责数据集，测试用例控制器把算法配置展开成多个 TestCase，单个 TestCase 执行 paradigm 后调用 metrics 函数同时计算业务指标与系统指标，最后交给 StoryManager 排行和出报告。本课题要在这套骨架上补“云边 AI Infra 故障修复智能体”的故障注入、智能体接入、安全审批、结果验证和失败回滚，并用修复率、根因定位、时延、工具效率、操作安全与推理 SLO 六个维度打分。它和我做 Atlas 的“任务集→推理→判分→汇总报告”是同一套评测思维，Python 也正对我现有技术栈；我的切入点是先跑通 1 个故障场景的配置与指标，再扩到 5 个场景。主要短板是 Docker/Kubernetes、KubeEdge 和 vLLM 运维经验，需要边读示例边补。

- **为什么适合我**：Python 为主，和现有 `qa_v1` / `copywriting_v1` / `codefix_v1` 的判分与汇总经验直接复用；评测框架的“场景—数据集—运行器—指标—报告”五层结构与我已有的 `run_matrix.py` / `score_matrix.py` / `recommend.py` 思路一致。
- **主要风险**：故障注入涉及容器、K8s、云边通信，本地可能只能读代码和做单元级验证；正式开发前要确认是否有测试集群或轻量模拟方案。

---

## 2. vLLM Semantic Router：全栈智能 vLLM 推理路由体系（第二）

- **社区 / 导师**：vLLM Semantic Router / 周瑾瑜（zhoujinyu@tongji.edu.cn）
- **产出要求（官方）**：分析 NVIDIA Dynamo、llm-d、Kthena、AIBrix、vLLM Router、SGLang Model Gateway、Ray Serve LLM 七种路由框架的内部机制；设计模型级语义路由与实例级推理路由的协同机制；完成 vLLM Semantic Router 与七种框架的协同路由实现；构建真实多模型、多实例环境，从任务成功率、TTFT、TPOT、端到端延迟、吞吐量与负载均衡评估。
- **仓库读到的结构**：主仓是 Go 1.25 工程；`config/config.yaml` 用 v0.5 配置声明 listeners、signals、decisions 与路由策略；`pkg/decision/engine.go` 将规则树按 AND/OR/NOT 递归求值，再按 Tier、优先级或置信度选择决策；`pkg/decision/selection.go` 处理可比置信度池与 catch-all 排序；`pkg/selection/` 有多因子、缓存亲和、会话感知等候选后端选择器；`bench/` 已有路由基准脚本。
- **200 字理解**：

  vLLM Semantic Router 是 Go 写的“模型与算力决策层”：配置里先定义 listeners、signals 和 decisions，`DecisionEngine` 用 AND/OR/NOT 规则树匹配请求特征，再按 Tier、优先级或置信度选出路由决策，`pkg/selection` 继续在候选后端之间按多因子、缓存亲和和会话状态做选择。它和 Atlas 正好互补：Atlas 离线回答“哪个模型在什么任务上够用”，Semantic Router 在线回答“这一个请求该交给哪个模型/实例”。本课题还把语义路由接到 Dynamo、llm-d、Kthena 等七种实例级路由框架，并用任务成功率、TTFT、TPOT、吞吐和负载均衡评估，故事线最完整。我的切入点是先复现一个 recipe/benchmark，比较固定模型与语义路由的差异，再做一个小策略或评估用例。风险是仓库大、Go/K8s/Envoy 生态要补，4 个月必须收敛到小闭环。

- **为什么适合我**：直接延续 Atlas 的“按质量、成本、延迟选模型”主线；面试时能把“离线评测 → 在线路由”讲成完整闭环。
- **主要风险**：需要 Go/Rust 中至少一门，且要理解 Envoy/Kubernetes、KV Cache、Prefill/Decode 分离；七种框架全量协同对大一来说工作量偏大，必须先确认导师是否接受聚焦其中 1–2 种或先做评测基准。

---

## 3. 讯飞 SkillHub：基于容器隔离的 Agent Skill 自动化评测平台（第三）

- **社区 / 导师**：讯飞开源 / 陈松年（snchen5@iflytek.com）
- **产出要求（官方）**：在 SkillHub 中实现评测任务、数据集和报告模型，定义统一 Runner 协议（创建、查询、取消、日志、报告）；评测集支持 `USER_PROVIDED`（custom）和 `MODEL_GENERATED`（auto，调用真实模型生成并冻结快照）；接入真实 Agent 运行时，在 Docker 隔离环境中加载执行 Skill，采集执行日志与 Agent 轨迹；由规则评测器判分并生成逐例结果与综合报告；处理超时、异常退出、临时资源清理、重启恢复与重复报告。
- **仓库读到的结构**：Spring Boot 多模块 Maven 工程；`server/` 下分 `skillhub-app`、`skillhub-auth`、`skillhub-domain`、`skillhub-infra`、`skillhub-storage`、`skillhub-search`、`skillhub-notification` 等；`skillhub-domain` 已有 `skill`、`namespace`、`auth`、`audit`、`review`、`security`、`suite` 等聚合；`skillhub-app` 有 controller、service、repository、filter、task 等分层；`openspec/` 存规格文档。
- **200 字理解**：

  SkillHub 是 Spring Boot 多模块工程，后端把认证、领域模型、基础设施、存储、搜索、通知和 Web 层拆开，领域层已有 skill、namespace、auth、audit、review、security 等模型，说明 Skill 包、版本、命名空间、RBAC 和审计日志已有基础。本课题要补的是“评测任务、评测集、Runner 协议、隔离执行与报告”这条链路：custom 接收用户测试集和校验规则，auto 调真实模型生成同 Schema 测试集并冻结快照；Runner 在 Docker 里加载并执行 Skill，收集 Agent 轨迹、日志和产物，再由规则评测器逐例判分、汇总报告，同时处理超时、取消、异常清理和重启恢复。它和 Atlas 的“任务集→推理→判分→报告”高度同构，只是把被评对象从模型回答换成 Agent Skill；我需要补 Java/Spring Boot、Docker 隔离和 React/TypeScript。风险是 Java 技术栈目前几乎零基础，4 个月内同时补后端、容器和前端压力最大。

- **为什么适合我**：评测平台的经验可迁移，且“容器隔离 + Runner + 逐例报告”是很实在的工程经历。
- **主要风险**：技术栈以 Java/Spring Boot/React 为主，与当前 Python 主线差异最大；Docker 隔离与任务恢复涉及较多工程细节，作为第一份 OSPP 申请胜率偏低。

---

## 下一步（W3 申请书前）

1. **2027-03 官网复核**：确认 2027 年项目列表是否保留以上编号/课题；若课题变化，按同标准重选 3 个。
2. **先联系首选导师**：给胡时京老师发一封短邮件，附 GitHub 仓库与报告链接，明确提到的代码位置（`core/testcasecontroller/testcase/testcase.py`、`examples/llm-agent`）和可投入时间；若 7 天无回复，再联系第二候选周瑾瑜老师。
3. **申请书主线（以 Ianvs 为例）**：个人陈述突出 Atlas 的“自建任务集 + 规则/LLM 判分 + 5 模型 × 3 任务集”经历；技术方案按“故障场景定义 → 注入与回滚 → Agent 接入 → 六维指标 → CSV/JSON/排行报告 → CLI”拆成 4 个月里程碑；时间表避开 6 月期末。
4. **小实验预热**：不租 GPU，先在本地读 `examples/llm-agent` 的配置，画出 Ianvs 从配置到报告的数据流图，作为申请书的架构图素材。