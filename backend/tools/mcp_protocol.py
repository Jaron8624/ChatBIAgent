"""
MCP (Model Context Protocol) 工具协议实现

遵循 JSON-RPC 2.0 规范，支持 tools/list 和 tools/call 标准方法。
包含：
- MCPToolServer: 服务端，工具注册/发现/调用
- MCPToolClient: 客户端，用于 Agent 调用外部 MCP Server
- LLMReranker: 用 LLM 对候选工具进行相关性打分重排

注意：本地工具注册/路由为进程内实现；外部 MCP Server 接入基于官方 mcp SDK
（mcp.ClientSession，延迟导入），握手与协议版本协商由 SDK 完成。
"""

import os
from copy import deepcopy
from collections import deque
from fnmatch import fnmatchcase
import json
import inspect
import math
import time
from contextvars import ContextVar
from jsonschema import ValidationError, validate as validate_json_schema
import asyncio
import logging
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, replace
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI  # noqa: F401 保留，便于回退 LLM_PROVIDER
from infra.llm_provider import create_chat_model
from infra.tracing import traced_operation
from tools.tool_approvals import ToolApprovals
from tools.mcp_plugins import configured_plugins, tenant_allowed

logger = logging.getLogger(__name__)
load_dotenv()


@dataclass(frozen=True, slots=True)
class ToolEvent:
    name: str
    side_effect: str
    status: str
    duration_ms: float


class ToolCallRejected(RuntimeError):
    """A validated runtime denied the call before handler dispatch."""


class ToolOutcomeUncertain(RuntimeError):
    """A non-read-only tool started; no confirmed safe outcome exists."""


def validate_tool_arguments(arguments, schema):
    """Reject non-JSON objects, NaN and invalid JSON schema before dispatch."""
    if not isinstance(arguments, dict):
        raise ValueError("invalid_tool_arguments")

    def visit(v):
        if isinstance(v, dict):
            if not all(isinstance(k, str) for k in v):
                raise ValueError("invalid_tool_argument_key")
            for child in v.values():
                visit(child)
        elif isinstance(v, list):
            for child in v:
                visit(child)
        elif not isinstance(v, (str, int, float, bool, type(None))):
            raise ValueError("invalid_tool_argument_value")

    visit(arguments)
    json.dumps(arguments, allow_nan=False, sort_keys=True)
    validate_json_schema(arguments, schema)


class ExternalToolTimeout(RuntimeError):
    """Transport deadline elapsed without a confirmed result."""


@dataclass
class ToolDefinition:
    """MCP 工具定义"""
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Optional[Callable] = None
    category: str = "general"
    side_effect: str = "unknown"
    server_context: bool = False
    parallel_safe: bool = False
    plugin_tenants: tuple[str, ...] | None = None
    approval_required: bool = False


def _bind_query_arguments(schema, query, user_id, tenant_id):
    """Only bind inputs available from the query and trusted identity."""
    properties = schema.get("properties", {})
    arguments = {
        key: value for key, value in {"user_id": int(user_id), "tenant_id": str(tenant_id or "default")}.items()
        if key in properties
    }
    for key in schema.get("required", []):
        if key in arguments:
            continue
        if key in {"query", "search_query", "search", "input"}:
            arguments[key] = query
        elif key == "order_id":
            import re
            match = re.search(r"\bWM\d+\b", query)
            if match:
                arguments[key] = match.group(0)
    try:
        validate_tool_arguments(arguments, schema)
    except (ValidationError, ValueError, TypeError, RecursionError):
        return None
    return arguments


# ==================== MCP Server ====================
class MCPToolServer:
    """MCP 工具协议服务端 — JSON-RPC 2.0"""

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}
        self._tool_revisions: Dict[str, int] = {}
        self._last_revision = 0
        self._before_hooks = []
        self._after_hooks = []
        self._approvals = ToolApprovals()
        self._call_log = deque(maxlen=256)
        self._denied = tuple(x.strip() for x in os.getenv("MCP_DENIED_TOOLS", "").split(",") if x.strip())
        self._timeout = float(os.getenv("MCP_CALL_TIMEOUT", "30"))
        if not math.isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError("MCP_CALL_TIMEOUT must be finite and positive")

    def add_hook(self, phase, callback):
        """Trusted, nonblocking local callbacks. Only explicit True allows dispatch."""
        if phase not in ("before", "after") or not callable(callback) or inspect.iscoroutinefunction(callback):
            raise ValueError("invalid_tool_hook")
        hooks = self._before_hooks if phase == "before" else self._after_hooks
        if callback not in hooks:
            hooks.append(callback)

    @staticmethod
    def _notify(callback, event):
        try:
            decision = callback(event)
            if inspect.iscoroutine(decision):
                decision.close()
                raise TypeError("async_tool_hook")
            return decision is True
        except Exception as exc:
            logger.warning("MCP hook failed (%s)", type(exc).__name__)
            return False

    def register_tool(self, tool: ToolDefinition):
        """注册工具"""
        self._tools[tool.name] = replace(tool, input_schema=deepcopy(tool.input_schema))
        self._last_revision += 1
        self._tool_revisions[tool.name] = self._last_revision
        logger.info(f"MCP 工具已注册: {tool.name}")

    def register(
        self,
        name: str,
        description: str,
        input_schema: Dict[str, Any],
        category: str = "general",
    ):
        """装饰器方式注册工具"""
        def decorator(func):
            tool = ToolDefinition(
                name=name,
                description=description,
                input_schema=input_schema,
                handler=func,
                category=category,
            )
            self.register_tool(tool)
            return func
        return decorator

    def _requires_approval(self, tool):
        return tool.approval_required or self._approvals.required(tool.name)

    def _available(self, tool):
        from infra.session_inbox import background_dispatch
        from governance.context import current
        from infra.agent_runtime import active
        scope = active.get()
        while scope:
            allowed = scope.profile["tools"]
            if "*" not in allowed and tool.name not in allowed:
                return False
            scope = scope.parent
        business = current()
        patterns = business.policy.get("denied_tools", ()) if business else ()
        if any(fnmatchcase(tool.name, pattern) for pattern in (*self._denied, *patterns)):
            return False
        return tenant_allowed(tool.plugin_tenants) and (
            not background_dispatch.get() or tool.side_effect == "read_only"
        )

    def list_tools(self, *, show_restricted=False) -> Dict[str, Any]:
        """tools/list 标准响应"""
        return {
            "jsonrpc": "2.0",
            "result": {
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": deepcopy(t.input_schema),
                        "category": t.category,
                        "side_effect": t.side_effect,
                        "parallel_safe": t.parallel_safe,
                        "requires_approval": self._requires_approval(t),
                        "registry_revision": self._tool_revisions[t.name],
                    }
                    for t in self._tools.values()
                    if self._available(t) and (show_restricted or not self._requires_approval(t))
                ]
            },
            "id": None,
        }

    @traced_operation("tool.call", layer="L3", stage="tool")
    async def call_tool(
        self, name: str, arguments: Dict[str, Any], *, expected_revision: int | None = None,
        reviewer: tuple[str, int] | None = None, approval_token: str | None = None,
    ) -> Dict[str, Any]:
        """tools/call 标准响应"""
        started = time.perf_counter()
        tool = self._tools.get(name) if isinstance(name, str) else None
        from infra.tracing import current_trace
        tracing = current_trace()
        active_span = tracing.current_span(tracing.root.trace_id) if tracing else None
        if active_span:
            active_span.tag("tool.name", name if tool else "unknown")
            if tool:
                active_span.tag("tool.category", tool.category)
                active_span.tag("tool.side_effect", tool.side_effect)
        status = "cancelled"
        dispatched = False
        try:
            if not tool or not self._available(tool):
                status = "denied"
                return self._error(-32601, "tool_unavailable")
            if expected_revision is not None and self._tool_revisions.get(name) != expected_revision:
                status = "stale"
                return self._error(-32010, "tool_registration_changed")
            if not tool.handler:
                status = "unconfigured"
                return self._error(-32603, "missing_tool_handler")
            from infra.agent_runtime import active, LimitExceeded
            scope = active.get()
            if scope and hasattr(scope, "check_tool"):
                try:
                    scope.check_tool(name)
                except (PermissionError, LimitExceeded):
                    status = "denied"
                    return self._error(-32015, "tool_budget_or_role_denied")
            if not isinstance(arguments, dict):
                status = "invalid"
                return self._error(-32602, "invalid_tool_arguments")
            arguments = deepcopy(arguments)
            if name in {"search_knowledge_base", "get_memory"} and not tool.server_context:
                from core.context_store import require_tool_identity
                try:
                    owner, tenant, _ = require_tool_identity()
                except PermissionError:
                    status = "denied"
                    return self._error(-32015, "tool_identity_denied")
                arguments = dict(arguments)
                arguments.update(user_id=owner, tenant_id=tenant)
            try:
                validate_tool_arguments(arguments, tool.input_schema)
                # JSON schemas may legally allow additional properties; the
                # actual Python contract must also accept the arguments.
                inspect.signature(tool.handler).bind(**arguments)
            except (ValidationError, ValueError, TypeError, RecursionError):
                status = "invalid"
                return self._error(-32602, "invalid_tool_arguments")

            revision = self._tool_revisions[name]
            event = ToolEvent(name, tool.side_effect, "before", 0)
            if not all(self._notify(hook, event) for hook in tuple(self._before_hooks)):
                status = "blocked"
                return self._error(-32014, "tool_hook_denied")
            if self._tool_revisions.get(name) != revision or not self._available(tool):
                status = "stale"
                return self._error(-32010, "tool_registration_changed")
            if approval_token is not None and not self._requires_approval(tool):
                status = "denied"
                return self._error(-32013, "invalid_or_expired_approval")
            if self._requires_approval(tool):
                status = "denied"
                if not reviewer:
                    return self._error(-32012, "approval_required")
                contract = [tool.input_schema, tool.description, tool.category, tool.side_effect,
                            tool.plugin_tenants, tool.approval_required, self._denied, self._approvals.patterns]
                async with asyncio.timeout(10):
                    accepted, ticket = await self._approvals.check(
                        reviewer, name, revision, arguments, approval_token, contract
                    )
                if self._tool_revisions.get(name) != revision or not self._available(tool):
                    status = "stale"
                    return self._error(-32010, "tool_registration_changed")
                if ticket:
                    status = "awaiting_approval"
                    response = self._error(-32012, "approval_required")
                    response["error"]["ticket"] = ticket
                    return response
                if not accepted:
                    return self._error(-32013, "invalid_or_expired_approval")

            # Cancelling a waiter cannot undo writes or kill a worker thread.
            # Never retry an uncertain side effect.
            from infra.agent_runtime import tool_execution, reserve_tool
            # Authorize and persist the budget admission before handler code is
            # allowed to execute; this can fail without any side effect.
            try:
                await reserve_tool(name)
            except (PermissionError, LimitExceeded):
                status = "denied"
                return self._error(-32015, "tool_budget_or_role_denied")
            if self._tool_revisions.get(name) != revision or not self._available(tool):
                status = "stale"
                return self._error(-32010, "tool_registration_changed")
            timeout = self._timeout
            cursor = scope
            while cursor:
                timeout = 0 if cursor.closed else min(timeout, cursor.remaining())
                cursor = cursor.parent
            if timeout <= 0:
                status = "denied"
                return self._error(-32015, "tool_budget_or_role_denied")
            with tool_execution(name, tool.side_effect, admitted=True):
                dispatched = True
                async with asyncio.timeout(timeout) as deadline:
                    if asyncio.iscoroutinefunction(tool.handler):
                        result = await tool.handler(**arguments)
                    else:
                        from infra.async_io import run_tool
                        result = await run_tool(tool.handler, **arguments)
                        if inspect.isawaitable(result):
                            result = await result
            if deadline.expired():
                raise TimeoutError
            structured = result
            if isinstance(result, str):
                try:
                    structured = json.loads(result)
                except (ValueError, TypeError):
                    structured = None
            is_error = isinstance(structured, dict) and (
                bool(structured.get("error")) or structured.get("ok") is False
                or structured.get("isError") is True or structured.get("success") is False
            )
            # Failure returned after mutation is ambiguous unless the tool is
            # explicitly read-only. Never label it a successfully completed call.
            status = ("error" if tool.side_effect == "read_only" else "uncertain") if is_error else "success"

            return {
                "jsonrpc": "2.0",
                "result": {
                    "isError": is_error,
                    "outcome_uncertain": is_error and tool.side_effect != "read_only",
                    "content": [
                        {"type": "text", "text": str(result) if result is not None else ""}
                    ]
                },
                "id": None,
            }
        except (TimeoutError, ExternalToolTimeout):
            if not dispatched:
                status = "denied"
                return self._error(-32015, "tool_preflight_timeout")
            status = "timeout" if tool.side_effect == "read_only" else "uncertain"
            return self._error(-32011, "tool_" + status)
        except Exception as exc:
            logger.warning("MCP call failed (%s)", type(exc).__name__)
            if not dispatched:
                status = "denied"
                return self._error(-32015, "tool_preflight_failed")
            status = "failed" if tool.side_effect == "read_only" else "uncertain"
            return self._error(-32603 if status == "failed" else -32011,
                               "tool_execution_failed" if status == "failed" else "tool_uncertain")
        finally:
            if active_span:
                active_span.tag("tool.outcome", status)
            duration = round((time.perf_counter() - started) * 1000, 3)
            event = ToolEvent(tool.name if tool else "unknown", tool.side_effect if tool else "unknown",
                              status, duration)
            for hook in tuple(self._after_hooks):
                self._notify(hook, event)
            self._call_log.append({
                "tool": tool.name if tool else "unknown",
                "timestamp": time.time(),
                "duration_ms": duration,
                "status": status,
            })

    @staticmethod
    def _error(code: int, message: str):
        return {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": None}

    def get_call_log(self) -> List[Dict]:
        return [entry.copy() for entry in self._call_log]


# ==================== MCP Client ====================
class MCPToolClient:
    """MCP 客户端 — 连接本地注册表，为 Agent 提供统一的发现/调用入口"""

    def __init__(self, server_url: Optional[str] = None):
        self.server_url = server_url
        self._local_tools: Dict[str, ToolDefinition] = {}

    def connect_local(self, server: MCPToolServer):
        """连接到本地 MCP Server"""
        self._local_server = server

    async def list_tools(self) -> List[Dict[str, Any]]:
        """发现可用工具"""
        if hasattr(self, "_local_server"):
            result = self._local_server.list_tools()
            return result.get("result", {}).get("tools", [])
        return []

    async def call_tool(self, name: str, arguments: Dict[str, Any], *, expected_revision: int | None = None) -> str:
        """调用工具并返回文本结果"""
        if hasattr(self, "_local_server"):
            result = await self._local_server.call_tool(name, arguments, expected_revision=expected_revision)
            if "error" in result:
                message = result["error"]["message"]
                if message == "tool_uncertain":
                    raise ToolOutcomeUncertain(message)
                if (result["error"]["code"] in {-32601, -32602, -32010, -32012, -32013, -32014, -32015}
                        or message == "missing_tool_handler"):
                    raise ToolCallRejected(message)
                raise RuntimeError(message)
            contents = result.get("result", {}).get("content", [])
            texts = [c.get("text", "") for c in contents if c.get("type") == "text"]
            if result.get("result", {}).get("isError"):
                if result["result"].get("outcome_uncertain"):
                    raise ToolOutcomeUncertain("tool_uncertain")
                raise RuntimeError("\n".join(texts))
            return "\n".join(texts)
        raise Exception("No MCP server connected")


# ==================== LLM 工具重排器 ====================
class LLMReranker:
    """
    用 LLM 对候选工具按"该工具是否能解决此 query"进行相关性打分（0-10 分），取 Top-K。
    解决关键词匹配漏召回的问题。
    """

    SYSTEM_PROMPT = """你是工具选择专家。请评估每个候选工具对于解决用户 query 的适用性。

对每个工具输出 JSON 对象：
{"tool_name": "工具名", "score": 0-10, "reason": "简短理由"}

评分标准：
- 10: 完美匹配，工具直接解决 query
- 7-9: 高度相关，工具能解决核心需求
- 4-6: 部分相关，工具能解决部分需求或提供辅助信息
- 1-3: 弱相关，关联度较低
- 0: 完全不相关

输出格式：严格 JSON 数组，不要任何额外文字。
"""

    def __init__(self):
        self.model = create_chat_model(
            model_name=os.getenv("AGENT_BASE_MODEL", "qwen-plus"),
            temperature=0.0,
        )

    async def rerank(
        self, query: str, candidate_tools: List[ToolDefinition], top_k: int = 3
    ) -> List[ToolDefinition]:
        if not candidate_tools:
            return []

        tools_desc = "\n".join([
            f"- {t.name}: {t.description}"
            for t in candidate_tools
        ])

        prompt = f"""用户 query: {query}

候选工具：
{tools_desc}

请为每个工具评分并返回 JSON 数组。
"""
        try:
            response = await self.model.ainvoke([
                ("system", self.SYSTEM_PROMPT),
                ("human", prompt),
            ])
            content = response.content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]

            scores = json.loads(content.strip())
            if not isinstance(scores, list):
                scores = [scores]

            # 按 score 排序
            scored = []
            seen = set()
            for s in scores:
                if not isinstance(s, dict):
                    continue
                name = s.get("tool_name", "")
                score = float(s.get("score", 0))
                tool = next((t for t in candidate_tools if t.name == name), None)
                if tool and name not in seen and math.isfinite(score) and 0 < score <= 10:
                    scored.append((tool, score))
                    seen.add(name)

            scored.sort(key=lambda x: x[1], reverse=True)
            top_tools = [t for t, _ in scored[:top_k]]
            logger.info(
                f"LLM 重排结果: {[t.name for t in top_tools]} (from {len(candidate_tools)} tools)"
            )
            return top_tools
        except Exception as e:
            logger.warning("MCP reranker failed (%s)", type(e).__name__)
            # 降级：返回前 top_k 个
            # Do not turn malformed model output into arbitrary tool calls,
            # especially when a candidate has side effects.
            return []


# ==================== 统一工具路由器 ====================
class MCPToolRouter:
    """
    MCP 工具路由器：
    1. 从 MCP Server 获取候选工具
    2. QueryRewriter 改写 query
    3. LLMReranker 对工具打分重排
    4. 执行选中的工具
    """

    def __init__(self, server: MCPToolServer):
        self.server = server
        self.client = MCPToolClient()
        self.client.connect_local(server)
        self.reranker = LLMReranker()
        self._events = ContextVar(f"mcp_events_{id(self)}", default=None)

    @property
    def last_tool_events(self) -> List[Dict[str, Any]]:
        value = self._events.get()
        return value if value is not None else []

    @last_tool_events.setter
    def last_tool_events(self, value):
        self._events.set(value)

    async def route_and_execute(
        self,
        query: str,
        conversation_history: Optional[List[dict]] = None,
        top_k: int = 2,
        user_id: int = 0,
        tenant_id: str = "default",
        *,
        read_only_only: bool = False,
    ) -> List[str]:
        """
        查询改写 → 工具发现 → LLM 重排 → 执行 → 返回结果列表
        """
        from core.query_rewriter import QueryRewriter

        self.last_tool_events = []
        # 1. 查询改写
        rewriter = QueryRewriter()
        rewritten = await rewriter.rewrite(
            query,
            conversation_history,
            cache_scope=f"{tenant_id}:{user_id}",
        )

        # 2. 发现工具
        tools_data = await self.client.list_tools()
        candidate_tools = [
            ToolDefinition(
                name=t["name"],
                description=t["description"],
                input_schema=t.get("inputSchema", {}),
                category=t.get("category", "general"),
                side_effect=t.get("side_effect", "unknown"),
            )
            for t in tools_data
            if t["name"] != "search_knowledge_base" and (
                not read_only_only or t.get("side_effect") == "read_only"
            )
        ]

        arguments_by_tool = {}
        for tool in candidate_tools:
            arguments = _bind_query_arguments(tool.input_schema, rewritten, user_id, tenant_id)
            if arguments is not None:
                arguments_by_tool[tool.name] = arguments
        candidate_tools = [tool for tool in candidate_tools if tool.name in arguments_by_tool]
        if not candidate_tools:
            return []

        # 3. LLM 重排
        revisions = {item["name"]: item.get("registry_revision") for item in tools_data}
        top_tools = await self.reranker.rerank(rewritten, candidate_tools, top_k)

        # Re-rankers choose names only. Never trust a model to grant concurrency.
        registry = {t["name"]: t for t in tools_data}
        selected = list(dict.fromkeys(t.name for t in top_tools if t.name in arguments_by_tool))

        async def invoke(name):
            args = arguments_by_tool[name]
            meta = registry[name]
            internal = meta.get("category") in {"retrieval", "memory", "schema", "schema_retrieval", "knowledge"}
            event = {
                "tool_name": name, "tool_type": "internal" if internal else "business",
                "arguments": args, "side_effect": meta.get("side_effect", "unknown"),
            }
            started = time.perf_counter()
            try:
                revision = revisions.get(name)
                captured = {"expected_revision": revision} if revision is not None else {}
                result = await self.client.call_tool(name, args, **captured)
                event.update(status="success", result_summary=str(result)[:240])
                if name in {"execute_sql", "execute_sql_guarded"}:
                    event["result"] = result
                return event, f"{name}: {result}"
            except ToolOutcomeUncertain:
                event.update(status="uncertain", result_summary="ToolOutcomeUncertain")
                self.last_tool_events.append(event)
                from core.react_agent import ToolExecutionUncertain
                raise ToolExecutionUncertain("外部工具副作用未确认，停止后续调用")
            except Exception as exc:
                logger.warning("MCP tool failed %s (%s)", name, type(exc).__name__)
                event.update(status="error", result_summary=type(exc).__name__)
                return event, None
            finally:
                event["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)

        def parallel(name):
            meta = registry[name]
            return meta.get("side_effect") == "read_only" and meta.get("parallel_safe") is True

        # Unknown and mutating tools form barriers. Publish in ranking order.
        results = []
        cursor = 0
        while cursor < len(selected):
            end = cursor + 1
            if parallel(selected[cursor]):
                while end < min(cursor + 4, len(selected)) and parallel(selected[end]):
                    end += 1
            if end == cursor + 1:
                batch = [await invoke(selected[cursor])]
            else:
                batch = await asyncio.gather(*(invoke(n) for n in selected[cursor:end]))
            for event, line in batch:
                self.last_tool_events.append(event)
                if line is not None:
                    results.append(line)
            cursor = end
        return results


# ==================== 外部 MCP Server 接入（官方 SDK） ====================

class ExternalMCPServer:
    """
    外部 MCP Server 连接管理器 — 基于官方 mcp SDK（mcp.ClientSession）

    传输与协议层完全交给 SDK：stdio 走 StdioServerParameters + stdio_client，
    HTTP 走 streamablehttp_client；握手、协议版本协商、消息分帧、通知处理、
    标准错误码都由 SDK 实现，本类只保留连接生命周期管理和结果文本化。
    SDK 以延迟导入方式加载——只用内部工具时不强依赖 mcp 包。
    """

    REQUEST_TIMEOUT = 30.0  # 秒

    def __init__(
        self,
        name: str,
        command: Optional[str] = None,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        url: Optional[str] = None,  # HTTP 模式 URL
        headers: Optional[Dict[str, str]] = None,
    ):
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env or {}
        self.url = url
        self.headers = headers or {}
        self._owner_task = None
        self._ready = None
        self._shutdown = None
        self._session = None    # mcp.ClientSession
        self._connected = False
        self._tools: List[Dict] = []

    async def connect(self) -> bool:
        """Share a connection task without binding its lifetime to a request."""
        if self._owner_task is None or self._owner_task.done():
            self._ready = asyncio.get_running_loop().create_future()
            self._shutdown = asyncio.Event()
            self._owner_task = asyncio.create_task(self._serve(self._ready, self._shutdown))
        return await asyncio.shield(self._ready)

    async def _serve(self, ready, shutdown):
        # MCP's AnyIO task groups must exit in the task that entered them.
        try:
            from contextlib import AsyncExitStack
            from mcp import ClientSession, StdioServerParameters
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(15):
                    if self.url:
                        from mcp.client.streamable_http import streamablehttp_client
                        read, write, _ = await stack.enter_async_context(
                            streamablehttp_client(self.url, headers=self.headers or None))
                    elif self.command:
                        from mcp.client.stdio import stdio_client
                        env = dict(self.env) if self.env else None
                        params = StdioServerParameters(command=self.command, args=self.args, env=env)
                        read, write = await stack.enter_async_context(stdio_client(params))
                    else:
                        raise ValueError("missing_mcp_transport")
                    self._session = await stack.enter_async_context(ClientSession(read, write))
                    await self._session.initialize()
                    tools = await self._session.list_tools()
                    self._tools = [{"name": tool.name, "description": tool.description or "",
                                    "inputSchema": tool.inputSchema} for tool in tools.tools]
                self._connected = True
                ready.set_result(True)
                await shutdown.wait()
        except Exception as exc:
            logger.warning("外部 MCP [%s] 连接结束: %s", self.name, type(exc).__name__)
        finally:
            self._session = None
            self._tools = []
            self._connected = False
            if not ready.done():
                ready.set_result(False)

    @property
    def connected(self) -> bool:
        return self._connected

    async def list_tools(self) -> List[Dict]:
        """返回连接时发现并缓存的工具列表"""
        if not self._connected:
            return []
        return self._tools

    async def call_tool(self, name: str, arguments: Dict) -> str:
        """通过 SDK session.call_tool 调用外部 Server 的工具，返回拼接文本"""
        if not self._connected or self._session is None:
            raise RuntimeError(f"外部 MCP Server [{self.name}] 未连接")
        try:
            async with asyncio.timeout(self.REQUEST_TIMEOUT):
                result = await self._session.call_tool(name, arguments)
            texts = [
                c.text for c in result.content
                if getattr(c, "type", "") == "text"
            ]
            if result.isError:
                raise RuntimeError(f"工具 {name} 返回错误: {' '.join(texts)}")
            logger.info(f"外部工具执行成功: [{self.name}] {name}")
            return "\n".join(texts) if texts else str(result.content)
        except TimeoutError as exc:
            raise ExternalToolTimeout("mcp_transport_timeout") from exc
        except Exception as e:
            logger.warning("External MCP call failed %s (%s)", name, type(e).__name__)
            raise RuntimeError(f"工具 {name} 调用失败") from e

    async def disconnect(self):
        """Signal the owning task to release its SDK resources."""
        task = self._owner_task
        if task is None or task.done():
            return
        self._shutdown.set()
        if not (await asyncio.wait({task}, timeout=3))[0]:
            task.cancel()
            await asyncio.wait({task}, timeout=2)

class MCPServerPool:
    """MCP Server 连接池 — 管理多个外部 Server"""

    def __init__(self, plugins=None):
        self._servers: Dict[str, ExternalMCPServer] = {}
        self._local_server = MCPToolServer()
        self._plugins = plugins

    def register_external(
        self,
        name: str,
        command: Optional[str] = None,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        url: Optional[str] = None,
    ):
        """注册外部 MCP Server"""
        server = ExternalMCPServer(name, command, args, env, url)
        self._servers[name] = server
        logger.info(f"注册外部 MCP Server: {name}")

    async def connect_all(self):
        """连接所有外部 Server，并将外部工具以转发 handler 注册到本地 Server"""
        for name, server in self._servers.items():
            success = await server.connect()
            if not success:
                continue
            tools = await server.list_tools()
            plugin = self._plugins.get(name) if self._plugins is not None else None
            for tool in tools:
                tool_name = tool.get("name", "unknown")
                if plugin and tool_name not in plugin.tools:
                    continue
                # 函数工厂捕获 server 实例，调用时转发到外部 JSON-RPC
                def _make_handler(ext_server, ext_tool_name):
                    async def handler(**kwargs):
                        return await ext_server.call_tool(ext_tool_name, kwargs)
                    return handler

                handler = _make_handler(server, tool_name)
                self._local_server.register_tool(ToolDefinition(
                    name=f"{name}:{tool_name}",
                    description=tool.get("description", ""),
                    input_schema=tool.get("inputSchema", {}),
                    handler=handler,
                    category=name,
                    side_effect="read_only" if plugin and tool_name in plugin.parallel_reads else "unknown",
                    parallel_safe=bool(plugin and tool_name in plugin.parallel_reads),
                    plugin_tenants=plugin.tenants if plugin else None,
                    approval_required=not bool(plugin and tool_name in plugin.parallel_reads),
                ))
            logger.info(
                f"外部 MCP Server [{name}] 的 {len(tools)} 个工具已注册到本地 Server"
            )

    async def disconnect_all(self):
        """断开所有外部 Server"""
        await asyncio.gather(*(server.disconnect() for server in self._servers.values()))
        self._servers.clear()

    @property
    def all_connected(self) -> bool:
        return all(server.connected for server in self._servers.values())

    def get_local_server(self) -> MCPToolServer:
        return self._local_server

    def get_all_tools(self) -> List[Dict]:
        """获取本地 + 外部所有工具"""
        local_tools = self._local_server.list_tools().get("result", {}).get("tools", [])
        return local_tools

    @property
    def server_count(self) -> int:
        return len(self._servers)


# ==================== 便捷函数 ====================

def create_mcp_pool_from_env() -> MCPServerPool:
    """从环境变量加载外部 MCP Server 配置

    格式: MCP_SERVERS=name1:command1:arg1,arg2;name2:https://...
    示例:
      MCP_SERVERS=fetch:uvx:mcp-server-fetch,time:docker:run,mcp/time
    """
    plugins = configured_plugins()
    pool = MCPServerPool(plugins)
    # 格式: MCP_SERVERS=name1:command1:arg1,arg2;name2:url:https://...
    servers_env = os.getenv("MCP_SERVERS", "")
    if not servers_env:
        return pool
    for server_cfg in servers_env.split(";"):
        parts = server_cfg.strip().split(":")
        if len(parts) >= 2:
            name = parts[0]
            if plugins is not None and (name not in plugins or not plugins[name].enabled):
                continue
            if parts[1].startswith("http"):
                pool.register_external(name=name, url=":".join(parts[1:]))
            else:
                cmd = parts[1]
                args = parts[2].split(",") if len(parts) > 2 else []
                pool.register_external(name=name, command=cmd, args=args)
    return pool
