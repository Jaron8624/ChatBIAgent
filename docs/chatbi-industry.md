# 问数能力对照与验证

后续实现与测试见[聊天问数与多轮下钻](chat-analysis.md)和[指标工作台](studio.md)。下表保留首轮对照基线。后续已增加审批与撤销、数据投影、周期下钻、站内提醒、分组贡献和订单复购等能力。

## 两年订单为什么少了 10,756 单

样例库中 2025 年有 10,756 单，2026 年有 3,991 单。问“2025至2026年订单量是多少？”时，旧解析器只抓取后面带“年”的数字，SQL 能执行，但返回 3,991。现在先完整匹配问法，再将下单时间限定为从 2025-01-01 开始，到 2027-01-01 之前。数据库实际只记录到 2026-06-29，所以回答给出 14,747 单，同时标出数据覆盖范围。

## 八款产品的公开能力对照

下表对照功能设计，没有使用厂商内部实现，也没有在这些商业平台上跑同一批题。

| 官方参考 | 借鉴做法 | NexusMind 现有能力和本轮改动 | 尚需验证或建设 |
|---|---|---|---|
| [Looker](https://docs.cloud.google.com/looker/docs/conversational-analytics-overview) | 让问答复用语义模型 | 复用指标注册表，订单去重、销售额不含运费。净额缺口径时先澄清 | 团队维护模型、跨数据源血缘和变更影响分析 |
| [ThoughtSpot](https://docs.thoughtspot.com/cloud/26.12.0.cl/26-8-0-cl) | 从查询结果直接生成可交互图表 | 分组结果生成表格与 ECharts 事件，共用一份数据 | 多步筛选、钻取后继续追问 |
| [Genie](https://docs.databricks.com/aws/en/genie-agents/tune-quality) | 复用经过核验的查询资产 | 版本化日历模板和明确参数范围，未标记为人工认证 | 业务负责人审批、撤销和空间级发布 |
| [Cortex Analyst](https://docs.snowflake.com/en/user-guide/views-semantic/verified-query-repository) | 保留问题和规范查询配对 | 固定问题、独立参考 SQL 与逐行结果核验 | 按域检索相似问题并解释选例原因 |
| [Fabric](https://learn.microsoft.com/en-us/fabric/data-science/data-agent-example-queries) | 检验示例问题与查询 | 把 12 题和 3 个澄清场景接入 CI 配置 | 不同身份下真实仓库和语义模型的联合测试 |
| [Palantir AIP 所用的 Foundry 对象操作](https://www.palantir.com/docs/foundry/action-types/submission-criteria) | 每项业务操作独立校验权限和参数 | 保留现有治理和 SQL Guard，只做只读分析 | 业务对象写回、审批和补偿需接入目标系统 |
| [Salesforce Tableau Next](https://help.salesforce.com/s/articleView?id=analytics.tua_ai.htm&language=en_US&type=5) | 把主动洞察和对话结合 | 能按月或季度比较，缺基期时不报增长率 | 指标订阅、异常归因和 CRM 任务分派 |
| [SAP Business AI / Joule](https://help.sap.com/docs/SAP_ANALYTICS_CLOUD/00f68c2e08b941f081002fd3691d86a7/95dbe296761940c2bf4e18d54a20f3df.html?locale=de-de) | 结合业务语义呈现分析结果 | 同时显示下单时间、金额定义、数据边界和结果 | 财年、币种、组织层次与 ERP 授权 |

## 哪些开源项目适合复用思路

- [MetricFlow](https://github.com/dbt-labs/metricflow) 的指标建模适合管理时间粒度和聚合口径。当前沿用已有 MetricPlanCompiler，避免另建一套 SQL 执行环境。
- [Snowflake Semantic Model Generator](https://github.com/Snowflake-Labs/semantic-model-generator) 适合参考模型与示例查询维护方式。本项目用独立 SQL 对照，无需 Snowflake 账号。
- [WrenAI](https://github.com/Canner/WrenAI) 和 [Cube](https://github.com/cube-js/cube) 可分别对照检索上下文和统一语义服务。当前没有直接引入这些项目的代码或服务。

## 如何复测

在项目根目录准备 requirements.txt 和 python scripts/prepare_test_data.py 所需数据。将 backend 和仓库根目录加入 PYTHONPATH。使用离线测试环境，开启默认的选择性审核。

1. python scripts/calendar_probe.py 检验编译器、SQL Guard 与样例 SQLite。基线 ad776c3 用同一份脚本和同一数据库，12 题中 2 题直接查对，1 题查错，9 题交给后续处理。新版直接查对 12 题。未运行旧版模型回退，不能把 2/12 当作旧 Agent 答对率。
2. python scripts/calendar_probe.py --graph 从 LangGraph 入口执行到审核和答案事件，核对工具次数、数据、文字与图表。新版 12 题通过，另外 3 个净额问题均先澄清。没有进入 HTTP、浏览器、真实模型或生产仓库。监控对象使用测试替身。
3. python -m unittest discover -s tests 检验越权、非法日期、跨年、零分母、编译条件丢失等。

默认域且无项目覆盖时才匹配 olist.calendar.v1。只处理确定的自然年月、季度和最多四个连续年份。环比只允许月或季度。查询窗口采用左闭右开，1 月的环比取上一年 12 月。基期为零时不除零。用订单表最早和最晚下单日期判断边界，这只能发现首尾缺口，不能证明中间每天都完整。按月仅列出有数据的月份。以上测试是专门设计的回归题，未评估未见问法的泛化能力。
