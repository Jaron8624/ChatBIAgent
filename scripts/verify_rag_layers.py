import asyncio
import json
from uuid import uuid4
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from langchain_core.documents import Document
from core.orchestrator import Orchestrator
from infra.graph_checkpointer import initialize_graph_checkpointer, close_graph_checkpointer
from infra.postgresql_client import get_postgresql_client
from rag.knowledge_consistency import KnowledgeOperations, namespace_id
from rag.milvus_client import get_milvus_client


async def main():
    await initialize_graph_checkpointer()
    pg = await get_postgresql_client()
    milvus = await get_milvus_client()
    agent = Orchestrator()
    owner, tenant = 9192047, "default"
    tag = uuid4().hex[:12]
    name = "agentic_rag_fixture_" + tag
    kb = await namespace_id(pg, name, owner, tenant, create=True)
    assert (await pg.create_knowledge_base(kb, owner))["success"]
    manager = milvus.knowledge_base_manager
    operations = KnowledgeOperations(pg, milvus)
    content = "星河退款观察期。星河售后规定：退款观察期从签收日开始计算，长度为七天。运费补贴为每单五元。"
    child = Document(page_content=content, metadata={"parent_id": tag, "file_hash": tag})
    parent = {"parent_id": tag, "knowledge_base_id": kb, "file_hash": tag,
              "file_name": "synthetic-policy.txt", "text": content}
    try:
        distractor = "星河物流规定：退货运输时效为三天。"
        other = tag + "b"
        await operations.upload(kb, owner, other, "transport.txt",
            [dict(parent, parent_id=other, file_hash=other, file_name="transport.txt", text=distractor)],
            [Document(page_content=distractor, metadata={"parent_id": other, "file_hash": other})], [other])
        await operations.upload(kb, owner, tag, "synthetic-policy.txt", [parent], [child], [tag])
        await manager.client.flush(manager.collection_name)
        query = "请查询知识库里的星河退款观察期，从什么时候开始，持续几天？"
        for who, question in ((owner, query), (owner, "请查知识库，星河退货的运输时效是多久？"), (0, query)):
            response = await agent.process(query=question, user_id=who, tenant_id=tenant,
                                           session_id="rag-proof-" + uuid4().hex,
                                           knowledge_base_id=name if who else None)
            events = response.get("tool_events") or []
            searches = [e for e in events if e.get("tool_name") == "search_knowledge_base"]
            target = "签收日" if question == query else "退货运输时效为三天"
            hit = any(target in str(e.get("result")) and e.get("status") == "success" for e in searches)
            print(json.dumps({"authenticated": bool(who), "search_calls": len(searches), "evidence_hit": hit,
                              "statuses": [e.get("status") for e in searches],
                              "answer": response.get("final_response", ""),
                              "error": response.get("error_info"), "trace_id": response.get("trace_id")},
                             ensure_ascii=False), flush=True)
            assert not response.get("error_info")
            if who:
                assert hit
                answer = response["final_response"]
                if question == query:
                    assert "签收" in answer and any(x in answer for x in ("七天", "7天", "7 天"))
                else:
                    assert any(x in answer for x in ("三天", "3天", "3 天"))
            else:
                assert not searches
    finally:
        await operations.delete(kb, owner)
        await close_graph_checkpointer()


if __name__ == "__main__":
    asyncio.run(main())
