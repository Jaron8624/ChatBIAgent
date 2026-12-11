"""Agent execution adapters used by the Harness."""

from __future__ import annotations

import asyncio
import time
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Optional
from uuid import uuid4

from infra.skills_manager import Skill
from infra.llm_usage import UsageTracker

from .models import CandidateSpec, EvalCase, EvaluationStatus, ExecutionResult


@asynccontextmanager
async def isolated_knowledge_fixture(documents, user_id, tenant_id):
    """Publish a disposable private knowledge base using the ordinary indexer."""
    from langchain_core.documents import Document
    from infra.postgresql_client import get_postgresql_client
    from rag.knowledge_consistency import KnowledgeOperations, namespace_id
    from rag.milvus_client import get_milvus_client

    if not isinstance(documents, list) or not 1 <= len(documents) <= 10 or any(
        not isinstance(text, str) or not 1 <= len(text) <= 4000 for text in documents
    ):
        raise ValueError("invalid_harness_knowledge_fixture")
    if user_id <= 0:
        raise ValueError("harness_knowledge_fixture_requires_user")
    pg = await get_postgresql_client()
    milvus = await get_milvus_client()
    token = uuid4().hex
    name = "harness-fixture-" + token
    kb = await namespace_id(pg, name, user_id, tenant_id, create=True)
    if not (await pg.create_knowledge_base(kb, user_id))["success"]:
        raise RuntimeError("harness_fixture_creation_failed")
    ops = KnowledgeOperations(pg, milvus)
    try:
        parents = [{"parent_id": f"{token}-{i}", "knowledge_base_id": kb, "file_hash": token,
                    "file_name": "fixture.txt", "text": text} for i, text in enumerate(documents)]
        chunks = [Document(page_content=p["text"], metadata={"parent_id": p["parent_id"], "file_hash": token})
                  for p in parents]
        await ops.upload(kb, user_id, token, "fixture.txt", parents, chunks, [token])
        await milvus.client.flush(milvus.knowledge_base_collection)
        yield name
    finally:
        await ops.delete(kb, user_id)


class InProcessAgentExecutor:
    """Runs baseline and candidate in the real Orchestrator without activating the candidate."""

    def __init__(self, orchestrator, timeout_seconds: float = 180.0):
        self.orchestrator = orchestrator
        self.timeout_seconds = timeout_seconds

    async def execute(
        self,
        case: EvalCase,
        candidate: Optional[CandidateSpec],
        run_id: str,
        repetition: int,
    ) -> ExecutionResult:
        query = str(case.input.get("query", "")).strip()
        if not query:
            return ExecutionResult(
                output={},
                status=EvaluationStatus.INVALID_INPUT,
                error="Harness case input.query is required.",
            )
        overlay = None
        if candidate and candidate.kind == "evolution_rule":
            payload = candidate.payload
            overlay = Skill(
                name=f"candidate_{candidate.candidate_id}",
                description=str(payload.get("trigger_pattern", "Harness candidate rule")),
                prompt_template=str(payload.get("action_prompt", "")),
                category="harness_candidate",
                tags=["harness", "candidate", "forced"],
                version=candidate.version,
            )

        started = time.perf_counter()
        session_id = f"harness_{run_id}_{case.case_id}_{repetition}"
        manager = self.orchestrator.skills_manager
        context = manager.candidate_overlay([overlay] if overlay else [])
        async with AsyncExitStack() as resources:
            resources.enter_context(context)
            tracker = resources.enter_context(UsageTracker())
            from governance.context import current
            principal = current()
            user_id = principal.user_id if principal else int(case.metadata.get("user_id", 900001))
            tenant_id = principal.tenant if principal else str(case.metadata.get("tenant_id", "default"))
            knowledge_base = case.input.get("knowledge_base_id")
            if "knowledge_fixture" in case.input:
                knowledge_base = await resources.enter_async_context(isolated_knowledge_fixture(
                    case.input["knowledge_fixture"], user_id, tenant_id))
            options = dict(user_id=user_id, tenant_id=tenant_id,
                           domain_id=principal.domain if principal else case.metadata.get("domain_id"),
                           knowledge_base_id=knowledge_base)
            if case.metadata.get("isolated_session"):
                from memory.session_recovery import get_session_manager
                manager = await get_session_manager()
                owned_sessions = set()

                async def capture_session(kind, data):
                    if kind == "session" and data.get("durable") and data.get("session_id"):
                        owned_sessions.add(data["session_id"])

                async def cleanup_sessions():
                    for sid in owned_sessions:
                        await manager.delete_session(sid, user_id, tenant_id)

                resources.push_async_callback(cleanup_sessions)
                options["on_event"] = capture_session
            async with asyncio.timeout(self.timeout_seconds):
                if prior := case.input.get("prior_query"):
                    seed = await self.orchestrator.process(query=prior, session_id=session_id, **options)
                    if seed.get("error_info") or not seed.get("final_response") or not seed.get("session_id"):
                        raise RuntimeError("harness_prior_turn_failed")
                    session_id = seed["session_id"]
                output = await self.orchestrator.process(
                    query=query, session_id=session_id, messages=list(case.input.get("messages") or []), **options)
        latency_ms = (time.perf_counter() - started) * 1000
        error_info = str(output.get("error_info") or "").strip()
        status = EvaluationStatus.INFRA_ERROR if error_info else EvaluationStatus.SUCCESS
        usage = tracker.snapshot()
        # A deterministic policy refusal legitimately makes zero model calls.
        # It is still fully accounted for and must not be confused with a
        # provider that forgot to report usage.
        if usage["calls"] == 0 and output.get("usage_available"):
            usage["complete"] = True
            usage["usage_complete"] = True
            usage["cost_complete"] = True
        raw_tokens = usage["total_tokens"]
        raw_cost = usage["estimated_cost"]
        usage_available = bool(usage.get("complete"))
        output["usage"] = usage
        output["usage_available"] = usage_available
        output["tokens_consumed"] = raw_tokens
        output["estimated_cost"] = raw_cost
        output["model_call_count"] = usage["calls"]
        return ExecutionResult(
            output=output,
            trace={"trace_id": output.get("trace_id"), "spans": output.get("spans", [])},
            status=status,
            error=error_info,
            latency_ms=float(output.get("latency_ms", latency_ms)),
            tokens=int(raw_tokens or 0),
            cost=float(raw_cost or 0.0),
            usage_available=usage_available,
            usage=usage,
            tool_events=list(output.get("tool_events") or []),
        )
