"""Test publication given fixed review decisions, without invoking a model."""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from core.orchestrator import Orchestrator


async def replay(row, approved):
    emitted = []

    async def emit(session, kind, payload):
        if kind in ("answer", "chart"):
            emitted.append((kind, payload))

    async def review(state):
        return {"reflection_passed": approved, "reflection_feedback": "controlled decision"}

    agent = object.__new__(Orchestrator)
    agent.monitor = SimpleNamespace(record=lambda *args, **kwargs: None)
    agent.reflection_agent = SimpleNamespace(process=review)
    agent._emit = emit
    value = row["expected"]
    displayed = value if approved else value + 1
    draft = f'{displayed}\n```chart\n{{"value":{displayed}}}\n```'
    state = {"query": row["question"], "intent": "data_query", "react_result": {"answer": draft},
             "final_response": draft, "tool_events": [{"tool_name": "execute_sql_guarded",
             "status": "success", "result": {"ok": True, "sql": row["sql"],
             "columns": ["count"], "rows": [[value]]}}]}
    state.update(await agent._synthesize_node(state))
    early = len(emitted)
    state.update(await agent._reflection_node(state))
    answers = [data["content"] for kind, data in emitted if kind == "answer"]
    charts = [data["option"] for kind, data in emitted if kind == "chart"]
    if approved:
        passed = answers == [draft] and charts == [{"value": displayed}] and state["final_response"] == draft
    else:
        passed = (not charts and len(answers) == 1 and answers == [state["final_response"]]
                  and draft not in answers[0] and bool(state.get("requires_human")))
    return dict(index=row["index"], approved=approved, early=early,
                retained_draft=state["final_response"] == draft,
                chart_count=len(charts), passed=not early and passed)


async def main(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()[1:]]
    if not records or not all(row["correct"] and row["ex"] for row in records):
        raise ValueError("Expected previously verified scalar responses")
    results = [await replay(row, approved) for row in records for approved in (True, False)]
    print(json.dumps(results))
    if not all(result["passed"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    asyncio.run(main(parser.parse_args().report))
