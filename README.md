# NexusMind

<div align="center">

### 语义驱动的多智能体 ChatBI 与数据洞察系统

**把自然语言问题转化为可信 SQL、可解释归因和可验证的数据结论。**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1%2B-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)](https://react.dev/)
[![SQLite](https://img.shields.io/badge/SQLite-Dual%20Dataset-003B57?logo=sqlite&logoColor=white)](https://sqlite.org/)
[![sqlglot](https://img.shields.io/badge/sqlglot-26.33.0-FF6B6B)](https://github.com/tobymao/sqlglot)

</div>

---

## 为什么是 NexusMind

大多数 NL2SQL 项目把自然语言直接交给 LLM 生成 SQL，但这会带来指标口径漂移、JOIN 路径失控、结果可执行却不可信等问题。

NexusMind 的核心原则是：**能确定的，不交给概率。** 系统将问题先解析为结构化中间表示（IR），对已定义业务指标走语义层确定性编译；对复杂复合分析走计划模板；对陌生问题才降级到 LLM 生成，并通过 SQL 守卫、字段级评测与全链路观测构成闭环。

```mermaid
graph LR
    Q["自然语言问题"] --> S["Supervisor：识别任务"]
    S --> SL["结构化问数：SchemaLinker"]
    S --> A["ReAct：按需调用工具"]
    A --> KB["检索知识库"]
    A --> G
    KB --> O
    SL --> R{"路由决策"}
    R -->|"指标命中"| SC["语义层<br/>确定性编译"]
    R -->|"复合问题"| CP["复合计划<br/>SQL 模板"]
    R -->|"为什么 / 异动"| RCA["根因分析<br/>假设拆解 + 取证"]
    R -->|"未命中"| LLM["LLM Fallback"]
    SC --> G["SQL Guard<br/>AST 校验 + 自修复"]
    CP --> G
    LLM --> G
    RCA --> DB["双 SQLite 数据集"]
    G --> DB
    DB --> O["结果 + 解释 + 评测追踪"]

    style SC fill:#34a853,color:#fff
    style CP fill:#4285f4,color:#fff
    style RCA fill:#9334e6,color:#fff
    style LLM fill:#f9ab00,color:#fff
    style G fill:#ea4335,color:#fff
```

## 项目亮点

| 高频方向 | 核心实现 | 可讲的价值 |
|---|---|---|
| 记忆系统 | 语义 / 情节 / 程序性三级长期记忆 + PostgreSQL 会话快照与 LangGraph 检查点 | 既保留稳定用户偏好，又不把一次性上下文无限塞进 Prompt |
| 上下文工程 | 工具结果两级截断、近轮保留、压缩前 Transcript 归档到 `ContextStore`、`recall_context` 按关键词延迟加载 | 将上下文截断从“直接丢信息”改为“可检索的按需回忆” |
| RAG + Rerank | 父子块切分、Milvus 稠密向量 + BM25 稀疏检索 + RRF 融合 + rerank | 兼顾召回率、关键词精确性与最终上下文完整度，并具备降级路径 |
| Agent 编排 | LangGraph Supervisor / ReAct / Coordinator / Reflection | 简单问题走快速路径，工具复合问题走循环，跨域任务拆解后并行执行 |
| MCP 与 Skills | 工具按 MCP 概念模型做发现、LLM 重排、参数推断与调用路由；Skills 动态注入流程知识 | 把模型能力与外部能力解耦，新增工具或流程不必改 Agent 主链路 |
| Schema 索引 | Domain → Table → Column 三级收敛，融合 DDL、业务定义和 SQL 示例的混合检索 | 降低大 Schema 噪声，减少选错表列，并为动态 Few-shot 提供样例 |
| NL2SQL 优化 | `MetricPlanCompiler`：14 指标、18 维度、NL → IR → 确定性 SQL；6 类复合计划 | 已定义口径不交给 LLM 概率生成，保证 JOIN、聚合和业务指标可审计 |
| SQL Guard | sqlglot AST 校验 → 执行反馈自修复 → 空结果 / LIMIT / NULL / 比率合理性检查 | 防止“可执行但不可用”的静默错误，并阻断非只读 SQL |
| 评测体系 | 域内、复合、泛化、Spider 四套评测；EX + 表命中率 + 行召回率 + 字段准确率 | 区分域内系统收益和开放域模型能力，失败可定位到表、行或单元格 |
| 可观测与审计 | JSONL Trace、错误 / 慢查询采样、IR / SQL / 路由链路记录 | 让每一次结论可复核，线上问题可定位 |

## 面试常考设计点

### 记忆系统：如何兼顾多轮连贯性和上下文成本？

NexusMind 将短期与长期记忆拆开。短期对话由 持久化会话快照与最近轮次上下文保证连贯；长期信息则按语义记忆、情节记忆和程序性记忆分类沉淀到持久层，并按照语义相似度、时近性和重要性进行融合排序。这样“用户偏好的指标口径”可以跨会话复用，而一次性的 SQL 结果不会无边界占用上下文窗口。

### 上下文工程：超长工具结果如何避免丢失？

工具输出先经过两级截断，避免单次查询挤占模型上下文；被截断的超长结果和压缩前会话会带 `ref_id` 归档到 `ContextStore`。后续 Agent 可通过 `recall_context` 按关键词、尾部或完整内容召回。这个设计的关键不是“压缩得更短”，而是把信息损失改造成可控的延迟加载。

### RAG + Rerank：为什么不是只做向量检索？

文档采用父子块策略：子块用于精细召回，父块用于恢复完整上下文；检索同时使用 Milvus 稠密向量、BM25 稀疏关键词和 RRF 融合，然后交给 rerank 重排。向量检索处理语义改写，BM25 保住表名、字段名等精确术语，rerank 在候选集合中筛选最相关证据。系统还保留混合检索失败降级为稠密检索、rerank 失败回退 RRF 的路径，优先保证可用性。

### Agent 编排：为什么不只用一个 ReAct Agent？

“统计订单数和评价数”可以分别执行，两份结果齐了再汇总。“先找销量第一的品类，再查它的退货率”需要上一步的结果。Supervisor 对独立步骤优先采用 Coordinator，对有依赖的步骤采用 ReAct。单一计数能通过语义编译、条件核对和结果校验时可以直接返回。需要审核的回答先核对工具证据，再决定是否展示。

### 如何复测

这些脚本需要隔离的测试环境。真实模型和向量服务可能产生费用。不要在生产环境开启演示身份。

* 在仓库根目录执行 `python -m unittest discover -s tests`。准备数据的命令为 `python scripts/prepare_test_data.py`。
* `python scripts/verify_agent_variants.py multi multi.jsonl` 通过本地 HTTP 流式接口发问，并从会话快照取出 SQL 在只读数据库重放。换成 `single` 和新的输出文件即可对比单 Agent。两题是同一组指标的不同问法。`library` 使用临时创建的借阅库。
* `field` 使用 [Penguins CSV](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv)。先将环境变量 `PENGUINS_CSV` 指向下载的文件。脚本核对哈希，只把公开分类字段的去重值写入测试编目。自有数据库可以在注册表中按表配置 `enum_values`，例如 `{"status":["OPEN","CLOSED"]}`。只填写已批准公开的字典，避免个人信息。
* `python scripts/eval_reflection.py unused review.jsonl --blind` 在已配置 DeepSeek 的环境中复跑八条固定审核题。完整脚本还支持 `--holdout` 和独立验证过的问数样本。这些题已用于调试，后续仅作回归。GitHub Actions 的手动审核任务只在 main 分支运行，需要环境 `model-evaluation` 及密钥 `DEEPSEEK_API_KEY`。模型服务错误或判定不符都会令任务失败。
* `verify_rag_layers.py` 需要 PostgreSQL、Milvus、Embedding 和对话模型。未配置重排服务时保留召回顺序。跨服务商使用重排时需单独设置 `RERANK_API_KEY`。记忆和规则晋升实验分别使用 `verify_managed_memory_runtime.py` 和 `verify_governance_runtime.py`。

### MCP 与 Skills：如何支持外部能力扩展？

例如同时核对订单和发货记录，Agent 可以同时发起两次独立读取。若下一步要写文件，就要等前两次读取结束，核对参数再决定是否执行。Skills 提供业务步骤，MCP 负责工具发现与调用。内部工具使用进程内注册表，外部服务使用标准 SDK 的 stdio 或 Streamable HTTP。

- **谁能调用**。部署方可通过 `MCP_DENIED_TOOLS` 禁用工具，通过 `MCP_APPROVAL_TOOLS` 增加需要确认的工具，按逗号分隔，支持通配符。命中禁用规则时优先拒绝。内置危险操作和额外指定的操作对自动路由隐藏。管理员在 MCP 控制台核对参数后只能放行一次。凭据绑定租户、用户、工具版本和参数，五分钟有效。默认在进程内保存。跨实例部署先运行项目数据库迁移，再设置相同的 `MCP_APPROVAL_RELEASE`（不可变发布标识，工具实现或服务地址变化必须换新）。PostgreSQL 只存票据哈希、调用摘要和到期时间。数据库不可用时拒绝执行，不回退到本地。领取后崩溃需核对实际结果并重新审批。
- **项目范围**。在业务策略文件的 `domains.<域>.projects.<项目>` 中配置 `planning_rules` 和 `denied_tools`。模型只接收当前项目及适用的上层规则。同名项目如需跨域共享可放在顶层 `projects`。禁用规则按层累加，适用于带业务上下文的 MCP 注册表调用。项目检查点绑定业务域、项目和有效策略。旧版项目检查点需重新运行。
- **同轮共享表结构**。同一 Coordinator 任务组中，已认证的数据与表结构子任务可复用另一个子任务通过内置 `get_table_schema` 取得的第一份有效快照。每次请求仍独立接受权限、工具版本与 Hook 检查。快照包含表结构和读取时的行数，查询最新数量应执行 SQL。记忆子任务不参与，任务组结束后丢弃，重新调度不会沿用旧通道。
- **运行观察**。在服务端用 `with infra.lifecycle.observe(callback):` 包住执行入口，同步回调可接收本轮请求、模型、实际压缩和子任务的状态。观测按异步上下文隔离，回调应保持轻量。每个子任务用计划序号标识，恢复时还会比对执行器和问题。无有效结果的任务不写成功快照，协调器标记未完成。请求 Trace 的 `lifecycle_counts` 汇总各阶段次数，压缩只保留归档引用时为 `archive_only`。
- **工具扩展**。受信任的服务端代码可以用 `server.add_hook("before", callback)` 注册非阻塞同步检查，只有显式返回 True 才能继续原有审批。检查会在申请和确认时分别执行，应保持无副作用。`after` 监听每次调用的结束状态，回调只能收到名称、副作用类型、状态和耗时。避免在回调中执行网络请求。
- **何时并发**。仅把经过核验的独立只读工具加入插件清单的 `parallel_reads`，必须是 `tools` 的子集。这也允许后台任务调用它们。普通路由对相邻的安全读取每批最多并发四个，按选择顺序返回。写入和未知操作单独执行。运行 `python scripts/mcp_parallel_probe.py` 可用固定选择和真实本地 MCP 进程复查耗时、执行重叠和等待顺序。
- **失败如何处理**。MCP 注册表的等待时间由 `MCP_CALL_TIMEOUT` 控制，默认 30 秒。等待超时无法保证工作线程或远端操作已停止，写入结果不明时应先核对状态。普通路由保留失败事件，仅把成功结果交给回答生成器。注册表最近 256 条调用摘要不含原始参数。

### Schema 索引：如何在大库里减少表列幻觉？

Schema 检索不把全量 DDL 直接塞给模型，而是先按领域、表、列三级收敛候选范围；语料同时包含 DDL、业务定义和历史 SQL 示例，并可动态挑选 Few-shot。对于开放域 Spider，脚本从 SQLite 的 DDL、外键和每表采样行构造 Schema Prompt，因此表命中率达到 97.0%。

### 自然语言转 SQL：具体做了哪些优化？

系统不是单一 Prompt。第一步是 SchemaLinker 抽取指标、维度、过滤、排序和 LIMIT，形成可检查的 IR；第二步按置信度路由到语义编译、复合模板、根因规划或 LLM fallback。语义层将 14 个指标与 18 个维度的口径、JOIN 路径和聚合逻辑固化为代码，复合计划覆盖多指标与派生比率；最后 SQL Guard 负责只读 AST 校验、方言问题修复和执行结果合理性检查。优化目标不是让模型“写得更像 SQL”，而是让查询结果更稳定、更可审计。

### 评测：为什么保留四项核心指标？

EX 只回答“最终结果是否正确”，无法说明错误发生在哪里。因此保留表命中率、行召回率和字段准确率，形成“选对表 → 查全行 → 值准确 → 整体对”的诊断链。组件级 EM、平均 Jaccard 等指标要么会受等价 SQL 写法干扰，要么只是 EX 的派生统计，所以不作为主叙事指标。四套评测分开报告，也避免把定制语义层的域内能力与开放域 LLM 裸能力混为一谈。

## 可量化结果

### 评测口径

下表是历史 SQL 评测快照。EX 比较查询结果，不能说明用户是否拿到了正确回答。完整问数评测还要检查本轮工具实际返回值、独立 SQL 的结果和流式最终回答。超时、拒答、缺少执行证据都算失败。

Northwind 回归集有两组。标量组检查基本计数和并发，关联组检查多表筛选、时间范围、分组与去重。例如按上级区域 Region 和按销售辖区 Territory 统计员工时，必须选用不同字段。这些题已经用于调试，不能代替陌生数据库测试。

### 历史 SQL 评测

| 评测集 | 题数 | EX | 覆盖目标 |
|---|---:|---:|---|
| 域内端到端集 | 15 | **100%（15/15）** | 语义层、复合计划、LLM fallback 混合链路 |
| 复合专项集 | 12 | **100%（12/12）** | 6 类复合计划及每类两种自然语言改写 |
| 域内泛化集 | 10 | **80%（8/10）** | 未见过的业务表述泛化能力 |
| Spider dev 全 20 库 | 99 | **78.8%（78/99，严格判等）** | 真实开放域 SQLite 数据、无语义层的 LLM 裸能力 |

### Spider 开放域四项核心指标

| 指标 | 结果 | 衡量的问题 |
|---|---:|---|
| EX（执行准确率，严格判等） | **78.8%（78/99）** | 结果集与 Gold SQL 完全一致 |
| 部分正确（Jaccard ≥ 0.8，不计入 EX） | 3 题 | 结果集高度重叠但不完全相等 |
| 表命中率（Schema Linking） | **97.0%（96/99）** | 是否选择了正确的表 |
| 行召回率（Field Recall） | **0.851** | Gold 中应返回的行是否被查全 |
| 字段准确率（Cell Accuracy） | **0.898** | 已匹配行中的单元格值是否正确 |

这四项指标对应一条完整验证链路：**选对表 → 查全行 → 值准确 → 整体对**。Spider 评测覆盖 20 个异构数据库、99 个问题，其中 10 个数据库达到 EX 满分；在无 few-shot、无自我一致性的 zero-shot 设定下，严格判等口径 EX 为 78.8%（另有 3 题 Jaccard ≥ 0.8 的部分正确，宽松口径合计 81.8%）。完整数据见 [`docs/eval_spider.json`](docs/eval_spider.json)，评测报告见 [`docs/evaluation_report.md`](docs/evaluation_report.md)。

## 核心能力

### 1. 可信 Text2SQL：从自然语言到确定性 SQL

```text
问题：最近三个月各品类销售额排名

SchemaLinker
  └─> IR: {
        metrics: [revenue],
        dimensions: [product_category],
        filters: [last_3_months],
        sort: revenue_desc
      }

MetricPlanCompiler
  └─> 选择指标定义、正确 JOIN 路径、GROUP BY 与排序规则
  └─> 输出可审计 SQL
```

语义层命中时，SQL 由编译器生成而非 LLM 即兴生成；未命中的开放问题才使用 LLM fallback。这使业务口径、关联路径和降级原因都可追溯。

### 2. SQL Guard：让“能执行”不等于“可信”

SQL Guard 分为三层：静态阶段用 `sqlglot` 解析 AST，拒绝写操作、无效表列与不兼容函数；执行阶段将数据库错误连同 Schema 反馈给模型，最多进行两轮自修复；结果阶段检查空结果、Top-N 与 LIMIT 一致性、NULL 占比和异常比率，识别“SQL 成功但结论不可用”的静默错误。

### 3. 评测与可观测：让每一次结论可复核

系统通过域内、复合、泛化和 Spider 四套独立评测区分工程体系收益与开放域泛化能力；线上 Trace 记录问题、Schema Linking IR、最终 SQL、执行耗时和错误上下文。EX 用于最终结果判定，表命中率、行召回率和字段准确率用于定位失败发生在选表、结果行还是单元格值。

### 关掉页面后查询会继续吗？

默认请求仍随连接关闭而取消。已有持久化会话启用「后台运行」后，工作台给新发起的普通问答带上 `continue_read_only: true`。服务端复用 8 小时后台授权，要求会话归属匹配、授权有效、未暂停，并从执行开始限制 MCP 工具为只读。临时会话和首次尚未建立授权的请求不会自动启用。

服务端写入本轮开始事件后，关闭页面只断开接收。原进程继续运行同一次任务并写入事件日志。重新打开页面可以按游标读回。暂停或关闭后台运行会撤销当前普通后台问答的执行许可，服务端每秒检查一次。恢复队列不会撤销已经发出的停止信号。取消不能撤回已提交到外部服务的请求。

部署时需要初始化 PostgreSQL 检查点表，已有策略表自动增加 `stop_generation` 列。关闭 `SESSION_BACKGROUND_QUEUE_ENABLED` 可禁用该功能。运行中的任务仍依赖原进程，进程退出后的恢复使用检查点。

### 子任务中断后怎样继续？

启用持久化检查点后，Coordinator 会分别保存计划、子任务结果和数据子任务的 ReAct 工具进度。同一次运行恢复时，已完成的步骤直接读取结果。未完成的步骤从已保存的工具记录继续。租户、用户、会话或业务策略不匹配时拒绝恢复。旧计划缺少当前要求的策略摘要时需要重跑。

单个子任务的等待上限由 `COORDINATOR_CHILD_TIMEOUT_SECONDS` 控制，默认 120 秒。超时会标记任务不完整，其他成功结果仍可查看。取消等待不能保证外部服务停止执行。如果工具执行结果不确定或证据无法保存，系统停止自动重试。

本地对照固定模型决策，在 SQL 返回并保存后中断，再用新容器读取 PostgreSQL 检查点。基线 `1d6f870` 恢复时重复查询 1 次，修改后为 0 次。两个结果与独立 SQL 核对均为 14,747 单。该实验只覆盖这一个中断位置。边界测试见 [test_child_boundary.py](tests/test_child_boundary.py)。

## 数据与技术架构

| 类别 | 选型与规模 |
|---|---|
| 域内数据 | Olist 巴西电商：14,747 笔订单、9 张表、8.9MB；Chinook 数字媒体：11 张表、984KB |
| 开放域数据 | Spider dev：20 个异构 SQLite 数据库、99 题评测样本 |
| 多智能体编排 | LangGraph StateGraph：Supervisor、ReAct、Coordinator、Reflection |
| 后端 | Python + FastAPI + LangChain / LangGraph |
| 前端 | Vite + React 19 + TypeScript + ECharts |
| SQL 基础设施 | SQLite ATTACH 跨库查询 + sqlglot 26.33.0 |
| 检索与记忆 | Milvus、BM25 稀疏检索、RRF 融合、rerank、PostgreSQL |
| 工程规模 | 12 个 ChatBI 核心模块、4 组评测脚本、34 项回归测试 |

## 项目结构

```text
NexusMind/
├── backend/
│   ├── chatbi/                 # ChatBI 核心：语义层、路由、SQL Guard、根因、字段评测
│   ├── core/                   # LangGraph 编排、多 Agent 协作、上下文管理
│   ├── evaluation/             # 评测、自进化、在线监控
│   ├── rag/                    # 文档处理、混合检索、Embedding Provider
│   ├── memory/                 # 会话恢复与长期记忆
│   └── tools/                  # SQL 执行与工具注册
├── frontend/                   # React ChatBI 控制台（对话、评测、监控、审计等页面）
├── data/
│   ├── olist.sqlite            # 电商数据集
│   ├── chinook.sqlite          # 数字媒体数据集
│   └── spider/                 # Spider 原始 SQLite 数据库
├── scripts/
│   ├── eval_chatbi.py          # 域内端到端评测
│   ├── eval_compound.py        # 复合指标专项评测
│   ├── eval_generalization.py  # 域内泛化评测
│   └── eval_spider.py          # Spider 开放域评测
├── tests/                      # 34 项回归测试
└── docs/                       # 架构、评测、项目亮点与面试材料
```

## 快速开始

### 1. 准备环境

要求 Python 3.12+、Node.js 20+；如需运行完整 RAG、记忆和多智能体服务，还需 Docker Compose。

```bash
git clone https://github.com/Jaron8624/ChatBIAgent.git
cd ChatBIAgent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell 可使用下面的命令完成同一流程：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

复制并填写本地环境变量文件。至少配置一个 OpenAI 兼容 LLM 服务；Embedding/Rerank 可以按需启用。

```bash
cp .env.example .env
```

```env
# Text2SQL / Agent 模型
DASHSCOPE_API_KEY=your_api_key
BASE_URL=https://api.deepseek.com/v1
AGENT_BASE_MODEL=deepseek-chat

# 开启图检查点时需配置 PostgreSQL 和加密密钥。以下密钥分别生成，不能直接使用示例值。
GRAPH_CHECKPOINT_ENABLED=true
GRAPH_CHECKPOINT_FERNET_KEY=your_generated_checkpoint_key
GRAPH_CHECKPOINT_POOL_SIZE=10
# 上下文原文存档使用 Fernet 加密。生成密钥后只放在本地 .env 或密钥管理服务中。
# python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
CONTEXT_STORE_FERNET_KEY=your_generated_fernet_key
# 回答合成输入预算估算值，需低于所用模型窗口并为输出预留空间
SYNTHESIS_INPUT_BUDGET=12000
SYNTHESIS_CONTEXT_WINDOW_TOKENS=16384
SYNTHESIS_OUTPUT_TOKENS=2048

# 可选：Embedding 与 rerank
EMBEDDING_PROVIDER=siliconflow
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_API_KEY=your_embedding_api_key

# 本地前端身份切换演示；部署环境由可信认证中间件提供用户身份
NEXUSMIND_ALLOW_HEADER_IDENTITY=false
```

本地身份选择器只有在本地 `.env` 中将 `NEXUSMIND_ALLOW_HEADER_IDENTITY` 设为 `true` 后才会生效；部署环境不要用浏览器请求头作为登录身份。
上下文存档密钥不要提交到 Git。未配置密钥时，系统会拒绝存档原文。

### 2. 启动后端与前端

```bash
# Terminal 1：FastAPI 后端
cd backend
PYTHONPATH=. uvicorn main:app --reload --port 8000
```

```bash
# Terminal 2：React 前端
cd frontend
npm install
npm run dev
```

后端 API 文档默认位于 `http://localhost:8000/docs`；前端开发服务器地址以 Vite 输出为准。

### 3. 使用 Docker 启动完整基础设施（可选）

默认 Compose 包含 PostgreSQL、etcd、MinIO、Milvus、数据库迁移任务、后台 worker、FastAPI 和前端。迁移任务成功退出是正常现象。前端入口为 http://127.0.0.1:5173，检查就绪状态时，经前端访问 /api/health/ready，直连后端访问 /health/ready。

```bash
docker compose up -d
docker compose ps
```

## 运行评测

### 会话恢复与并发

聊天记录保存可见问答，图检查点保存可恢复的执行状态。事件回放可以从选定位置新建会话，未完成的工具只显示状态，不会把父会话的执行权限或未完成操作带进分支。

每个后端进程默认给检查点分配 10 个 PostgreSQL 连接。执行锁占用时间较长，最多使用 5 个；快照锁最多使用 2 个；其余 3 个留给读写。这个上限不包括其他业务连接池。部署多个实例时应合计预算。

在隔离测试库中运行 `python scripts/verify_checkpoint_capacity.py`，需要建临时 schema 的权限。它会验证并发保存、同会话互斥、取消后再次获取锁及检查点重载，不会调用模型。

### 订单状态与直答

模型生成的问数结论、ReAct 回答和知识库检索回答先暂存正文和图表。审核通过后再发送，审核拒绝时只发送核验提示。进度事件仍可见，但首段答案要等审核结束。已经过确定性校验的快捷计数不需要再次生成。

使用 `python scripts/replay_review.py <已验证的标量评测.jsonl>` 检查发布行为。脚本对同一批题分别指定通过和拒绝，检查正文、图表与最终回答是否一致。这个回放不能衡量审核模型的误拒率。

例如用户只问已送达订单数，查询计划却没有状态筛选。即使 SQL 能执行，结果也不应直接展示。系统在执行前核对问题和计划，缺失、错用或额外添加状态时，退出计数快捷路径。

在已配置 Olist 的后端环境运行 `python scripts/verify_count_review.py`。脚本将五种问题与五种筛选计划交叉组合。正确计划应返回与独立 SQL 一致的计数，错误计划应在执行前退出。该测试不评估后续模型能否纠正答案。

离线 SQL 评测与整套 Agent 的端到端评测分开统计。前者核对查询结果，后者还要求流式请求正常结束并给出正确答案。保留超时、未执行和拒答样本。使用过的修复题只作回归，不作为陌生数据库泛化成绩。

```bash
# 进入项目根目录，确保 .env 中已配置 LLM
PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval_chatbi.py
PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval_compound.py
PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval_generalization.py
PYTHONUNBUFFERED=1 .venv/bin/python scripts/eval_spider.py
```

> Spider 评测默认会调用 LLM，并使用本地 `data/spider/spider_data/` 的真实数据库；首次运行前请确认数据文件已经准备完成。

## 关键文档

| 文档 | 内容 |
|---|---|
| [`docs/PROJECT_HIGHLIGHTS.md`](docs/PROJECT_HIGHLIGHTS.md) | 项目亮点总览与架构、评测图表 |
| [`docs/CHATBI_UPGRADE.md`](docs/CHATBI_UPGRADE.md) | ChatBI 演进过程、设计细节与失败案例归因 |
| [`docs/evaluation_report.md`](docs/evaluation_report.md) | 四套评测报告与 Spider 全库结果 |
| [`docs/eval_spider.json`](docs/eval_spider.json) | 99 个 Spider 样本的可复核原始评测数据 |
| [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) | 项目介绍、面试话术与 20 个深度 Q&A |

## 设计取舍

NexusMind 不宣称在任何陌生数据库上都能达到域内确定性编译的效果。域内 100% EX 来自“语义层 + SQL Guard + 评测驱动迭代”的系统设计；Spider 严格口径 78.8% 则刻画了脱离定制语义层后的开放域零样本能力。将两者分开报告，是为了区分工程体系收益与底座模型能力，也让后续优化有明确方向。

---

<div align="center">

**NexusMind — 连接业务语义与数据决策的智能分析中枢。**

</div>


### 按租户、业务域和项目提供规划说明

例如，所有报表都要注明统计日期，销售项目还要求先写金额单位。管理员可将前一条写在根目录，后一条写在项目目录。只有已获授权的请求会加载对应说明。文件不创建项目，也不能扩大表、工具或知识库权限。

默认不开启。需要时把 `BUSINESS_INSTRUCTION_ROOT` 指向服务端独立、可信的绝对目录。容器中只读挂载，禁止用户和工具写入，勿使用仓库根目录。说明会发送给模型，不要放凭据。根目录下的说明对所有租户可见。

下面的 Python 示例计算目录位置。租户名按 UTF-8 计算 SHA-256，业务域和项目名转成十六进制，避免大小写或路径分隔符导致串用。

```python
import hashlib
from pathlib import Path

root = Path("/etc/chatbi/instructions")
tenant = root / hashlib.sha256("A".encode()).hexdigest()
domain = tenant / "commerce".encode().hex()
project = domain / "sales".encode().hex()
for folder in (root, tenant, domain, project):
    print(folder / "AGENTS.md")
```

- 按根目录、租户、业务域、项目的顺序加入规划提示。同层优先读取非空的 `AGENTS.override.md`，缺失或空白才读取 `AGENTS.md`。更具体的展示要求由提示引导，实际权限仍由后端强制执行。
- 文件为 UTF-8，单文件与选中说明合计各限 8192 字节。超限、非法编码和链接文件会导致请求失败。更新时建议在可信目录原子替换。已选说明变化会改变策略指纹，旧任务需重新执行。
- 用 `python -m unittest discover -s tests -p test_directory_notes.py` 验证隔离与恢复。这个机制只按服务端业务范围读取，不扫描用户工作目录。
