# NexusMind Agent 运行时重构：可复现验收

基线：`3f5ae51`。使用公开资料校验设计，代码按 NexusMind 的数据、治理、租户与项目权限模型实现。这里的测试数据、模型与运行环境仅用于隔离验收，不代表线上 SLA；原始日志保留在本地，公开报告不包含密钥、个人/租户/会话标识或连接配置。

## 验收结论与范围

| 层级 | 代码与功能测试 | 真实验证限制 |
|---|---|---|
| P0 | Thread/Turn/Item、统一执行及权限、事件与原SQL路径已实现并通过回归 | 原生协议实际响应可证，前端复杂工具三题0/3执行；JSON数值2/3，不能声称此对照全通过 |
| P1 | Registry、局部上下文、归档、Hooks、动态归因、路由/降级机制已实现；受控真实提前摘要通过 | 真实HTTP长历史并非全成功；仅本地模型，跨供应商实测限于契约测试 |
| P2 | 预算、缓存、事件可信回读、两API PG恢复及Harness通过 | 10轮真实长会话8/10，保留长尾、无SQL失败及HTTP超时；不声明生产SLA |

## 设计参考

- OpenCode：[Agent](https://opencode.ai/docs/agents/)、[权限](https://opencode.ai/docs/permissions/)、[插件与事件](https://opencode.ai/docs/plugins/)、[compaction](https://github.com/anomalyco/opencode/blob/dev/packages/core/src/session/compaction.ts)。
- Codex App Server：[Thread/Turn/Item 与流式事件](https://developers.openai.com/codex/app-server)。
- Claude Code：[Hooks](https://code.claude.com/docs/en/hooks)、[子 Agent](https://code.claude.com/docs/en/sub-agents)、[权限控制](https://code.claude.com/docs/en/permissions)。仅参考公开机制，未声称复刻各产品私有实现。

## P0/P1/P2 代码与独立测试入口

| 项目 | 实现位置 | 验证入口 |
|---|---|---|
| P0 统一Thread/Turn/Item | `backend/infra/session_events.py`, `agent_runtime.py`, `backend/api.py`, `frontend/src/lib/api.ts` | `tests/test_agent_runtime.py`, `test_runtime_budget_cache_events.py`, `test_harness_trajectory_evidence.py`；浏览器与PG回放 |
| P0 Runtime / 恢复 | `backend/infra/agent_runtime.py`, `graph_checkpointer.py`, `backend/core/orchestrator.py` | `test_agent_runtime.py`、实际双进程和重启探针 |
| P0工具 | `backend/tools/mcp_protocol.py`, `execution.py`, `sql_executor.py`, `backend/chatbi/sql_guard.py` | `test_tool_model_runtime.py`, `test_latency_policy.py`, `test_semantic_sequence.py`；受限/未知副作用/真实SQL |
| P0 原生/JSON | `backend/infra/model_route.py`, `llm_provider.py`, `backend/core/react_agent.py` | `test_tool_model_runtime.py` 与真实浏览器对照 |
| P0 Supervisor | `backend/core/orchestrator.py`, `backend/chatbi/direct_route.py`, `backend/core/semantic_sequence.py` | `test_complex_execution.py`, `test_semantic_sequence.py`, 29题 |
| P1 Registry | `backend/infra/agent_profiles.json`, `backend/core/collaboration.py`, `backend/infra/agent_runtime.py` | `test_p1_context_registry_rca.py`, `test_child_boundary.py`, `test_coordinator_recovery.py` |
| P1 提前摘要/原文 | `backend/memory/warm_summary.py`, `session_recovery.py`, `backend/core/context_store.py` | `test_p1_context_registry_rca.py`, `test_context_compaction.py`, `test_context_safety.py` |
| P1 生命周期 | `backend/infra/lifecycle.py` | `test_p1_context_registry_rca.py`, `test_tool_model_runtime.py` |
| P1 动态归因 | `backend/chatbi/root_cause.py` | `test_p1_context_registry_rca.py`（主备证据、真实SQLite及边界） |
| P1模型路由 / P2熔断 | `backend/infra/model_route.py`, `llm_provider.py` | `test_tool_model_runtime.py`，部分流输出不自动拼接，进程内熔断 |
| P2预算/Token | `backend/infra/agent_runtime.py`, `model_route.py` | `test_runtime_budget_cache_events.py`，预留/实际/缺失成本分别统计，恢复不重置 |
| P2只读缓存 | `backend/infra/agent_runtime.py`, `backend/tools/sql_executor.py` | `test_runtime_budget_cache_events.py`；权限先行，身份/政策/文件版本/时效，失败不缓存 |
| P2子任务进度/证据 | `backend/core/collaboration.py`, `context_store.py`, `backend/api.py` | `test_coordinator_recovery.py`, `test_p1_context_registry_rca.py`，恢复只用已确认结果 |
| P2跨实例 | `backend/infra/graph_checkpointer.py`, `postgresql_client.py`, `session_events.py`, `backend/governance/service.py`, `backend/harness/store.py` | `test_governance_concurrent_binding.py`, `test_harness_concurrent_bootstrap.py`, 双独立进程/PG |
| P2 Harness | `backend/harness/trajectory.py`, `service.py`, `runtime.py` | `test_harness_trajectory_evidence.py`；独立SQL原始核对，不依赖回答自证 |
| P2真实长会话 | 实际 API、checkpoint / context store | 10轮8/10（含2个真实失败）；实际双实例子任务故障接管通过，见下 |

## 已确认数据库及恢复边界（独立环境）

双实例同一隔离PostgreSQL：并发冷启动从此前的初始化冲突、会话绑定唯一键冲突、缺session_id（错误HTTP/SSE被脚本误解析）逐步修复；最终4并发新会话+12跨实例连续轮次，16/16独立SQLite Oracle匹配。同会话并发一胜一拒，拒绝无SQL；重复请求HTTP409返回原执行映射；跨用户同租户、同用户跨租户回放均404。另有真实进程终止后接管检查点，旧写入拒绝。17个完成轮次及1失败轮次、289持久事件、无重复非空事件键。结果仅适用于隔离测试配置，不能外推为生产吞吐。

## 同条件浏览器实测

同数据快照、同本地Qwen2.5:1.5B、同29题顺序、串行浏览器、相同预热/评分/计量区间，实测两份独立数据库。原始完整数据由独立观察器与 PostgreSQL 读回核验；所有请求均计入分母。

| 指标 | 原始基线 | 最终 |
|---|---:|---:|
| 业务准确率 | 29/29 | 29/29 |
| 独立 SQL 对照行 | 136/136 | 136/136 |
| 实际物理 SQL | 26次/26题 | 26次/26题 |
| 有效澄清且无SQL | 3/3 | 3/3 |
| 严格事件协议 | 0/29（旧协议缺必要字段，不等于业务错误） | 29/29 |
| 事件回放一致性 | 29/29 | 29/29 |
| SSE / PG含用户事件 | 268 / 297 | 296 / 325 |
| 答案失败或超时 | 0 / 29 | 0 / 29 |
| Provider HTTP 请求尝试 / 200响应 | 37 / 36 | 36 / 36 |
| 模型响应 P50/P95 | 1 / 2 | 1 / 2 |
| 上报 Token 合计 | 12763 | 12782 |
| 平均端到端耗时 | 7.274s | 2.193s |
| P50 | 1.947s | 1.671s |
| P95 | 5.647s | 4.473s |
| 最大 | 144.242s | 5.664s |
| 缓存命中 | 未上报 | 0 |

最大长尾为一次实际 provider ConnectTimeout/HTTP500 后成功重试（无业务失败）。同题配对排除该异常仅供辅助分析：平均2.382→2.111s（约11.4%）；报告保留全样本分布。无重复物理SQL。真实29未进入native循环，不能替代专项。逐题、事件条数、模型请求、native/JSON、缓存和长会话见 [脱敏机器可读结果](runtime-refactor-results.json)。


曾有旧版运行记录 29/29 对 29/29、独立136行、各36模型请求、平均约2.49s，P95 6.20→6.81s。这组早于最终并发修复，保留为历史观察，并非最终结论。此次基线另有一次实际144.24秒网络超时后重试长尾：含在统计，不能归因单纯代码差异。首次候选业务全对，但严格事件28/29，发现真实 guard 执行缺失关联标识；修复后重跑。这些失败证据均保留本地，不抹去。

## 安装与迁移

部署至已有数据库前按既有 schema-bootstrap 维护流程明确升级 PostgreSQL schema（新增 turn receipt / event key）；生产不开启无授权的自动建表。旧事件仍可按旧协议读取；新的 Item v2 是增量映射。模型熔断和 SQL cache 是进程/轮次范围，不声明跨实例全局共享；提交后重启前台摘要预计算可丢弃，原文归档、历史和有效权限核验保留。费用只有配置且模型上报时才计入，缺失单独标注。对有副作用且执行结果不确定的工具不自动重试，需核对后恢复。

## 本地回归

最终冻结源码后端全量622项：619通过、3项因为离线全量环境不提供真实PG而跳过；随后使用同一41文件 SHA 校验的独立真实 PostgreSQL 再跑 P2 专项21/21（含这3项全部通过），无未运行的跳过项。前端测试15/15、build成功，现有大chunk提醒不影响构建。

```powershell
# 在项目已有依赖和安全隔离的测试数据库下运行
python -m unittest discover -s tests -v
cd frontend
npm test
npm run build
```

实际 PostgreSQL 专项必须配置独立测试数据库和稳定测试密钥；不要使用生产库或在公开日志、附件里写入密钥。

## 缓存开关与用量证据

固定隔离 SQLite 数据、同身份同 SQL、同样每组两次逻辑请求、无计时 warmup；关缓存物理执行2/命中0，开缓存物理执行1/命中1，四次结果相同（n=3,total=9）。单次实测关1.229/0.764ms，开1.058/0.417ms，仅用于证明实际物理执行和命中数量，不是模型或端到端加速结论。真实29题未产生重复查询可缓存命中，不把此合成重复查询实验外推至29题。模型 Token 以实际provider上报为准，预算预留、超额与缺失分别展示。

## 长会话与真实重启验证

早期候选实际10轮（受控压缩阈值2300/hard8000测试覆盖，非生产默认），8/10独立SQL答案正确；真实摘要响应4次、压缩成功3次。前6次均正确；第7轮25.781s实际压缩；第8轮159.619s含一次90s模型超时后正确；第9轮69.344s，无SQL成功结果，判错；第10轮180.114s HTTP超时，判错。没有手工重试或排除失败。在这10轮真实HTTP长会话中，提前摘要预热未采用：背景模型未及时完成，仍回落前台压缩。另独立真实本地模型受控历史（16条，threshold997/max8000）成功预热：仅1次真实模型HTTP200、前台采用不发第二次请求；前缀仍匹配，记录的摘要保留2025/PE/908，原文可回读，前台采用0.002s。仅证明机制可用，不推为真实10轮收益。跨实例归档访问及权限验证另列。说明：只有当前本地Qwen 1.5B及embedding，未增加付费模型；长会话模型质量/长尾仍是待改善边界。

更新后的最终源码实际双API进程共享PG：两个并行子任务中的第一项完成并持久化，第二项开始后测试停机点暂停；另一实例读取同一轮检查点，终止原服务导致SSE中断。重启原服务健康，第二实例接管原轮，读取已完成第一项，未重跑该SQL；仅执行第二项。两条独立SQL oracle均匹配（订单14747、评价8511），原实例重启后读回completed / 不可再次恢复。第一次只持久化14条事件，恢复中的第二个子任务有checkpoint证据但没有公开回放；修复后独立复测29条同轮事件，recovery_start单次，两组实际SQL call_id各自匹配，旧子任务restored与新子任务start/success可回读，terminal recovered completed、event_replay_complete=true。此测试使用受控故障注入暂停，不代表真实线上故障概率。

逐轮耗时（秒）：2.73、1.40、0.54、0.48、0.49、0.85、25.78、159.62、69.34、180.11。后两轮失败计入分母。该长历史批次早于最后的语义路径事件与native提示词修复，不冒称是最终40文件的完整复跑；实际重启接管使用最终源。

## 工具协议真实对照（前端确实进入 ReAct）

以同一候选（最后改动仅恢复事件边界，工具协议实现不变）、同一个本地 Qwen2.5:1.5B、同一公开 Chinook SQLite、同三道必须进入循环的题、同权限与独立 SQL oracle，比对 native / JSON。native 3/3 进入真实 ReAct、6 次真实 provider tool_calls，12 次模型 HTTP200，但均在实际调用前被流程判为无进展，0 次物理SQL、0/3业务通过，终止为无证据失败。没有保存模型原始参数值，无法判明具体无效参数，不能宣称成功执行。JSON 3/3 真实进入循环、2 次实际物理SQL、2/3 数值与 oracle 一致、16 次模型 HTTP200；1题拒答，没有SQL。2条正确数值的回答仍包含JSON包装，且其中1题把AlbumId求和措辞写成专辑数，不宣称语义措辞满分。两组6/6持久回放一致；安全性未被准确率压力削弱。不另调付费模型。另较早的隔离单工具真实模型探针 native/JSON 各1题都实际执行并与SQLite oracle 10756一致，属窄范围协议验证，不能取代上述前端失败。
