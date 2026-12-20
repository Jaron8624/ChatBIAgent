import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from infra.session_events import BranchBoundaryError, SessionEventJournal, branch_history


async def frames():
    for event in ({"type": "session", "session_id": "canonical", "run_id": "server-run"},
                  {"type": "answer", "content": "结果"}, {"type": "finished"}):
        yield f"data: {json.dumps(event)}\n\n"


class SessionEventTests(unittest.IsolatedAsyncioTestCase):
    def test_follow_only_latest_matching_open_stream(self):
        read = SessionEventJournal._stream_snapshot
        start = dict(type="session", session_id="s", run_id="r", durable=True)
        events = [(5, start), (9, dict(type="answer", content="first"))]
        self.assertEqual(read("s", "r", events), ("first", 5))
        for kind in ("finished", "interrupted", "error", "recovered"):
            self.assertEqual(read("s", "r", events + [(10, dict(type=kind))]), ("first", None))
        for change in (dict(session_id="x"), dict(run_id="x"), dict(durable=False)):
            self.assertIsNone(read("s", "r", [(1, {**start, **change})])[1])
        self.assertEqual(read("s", "r", events + [(10, start), (12, dict(type="answer", content="second"))]),
                         ("second", 10))

    async def test_records_the_user_message_and_public_events_under_server_session(self):
        journal = SessionEventJournal(7, "tenant")
        journal.append = AsyncMock(side_effect=[2, 3, 4, 5])
        streamed = [frame async for frame in journal.record_stream(frames(), "问题")]
        self.assertEqual([frame.splitlines()[0] for frame in streamed], ["id: 3", "id: 4", "id: 5"])
        calls = [call.args for call in journal.append.await_args_list]
        self.assertEqual({args[0] for args in calls}, {"canonical"})
        self.assertEqual({args[1] for args in calls}, {"server-run"})
        self.assertEqual([args[2]["type"] for args in calls], ["user", "session", "answer", "finished"])

    async def test_stream_links_only_committed_frames_not_global_sequence_neighbors(self):
        journal = SessionEventJournal(7, "tenant")
        journal.append = AsyncMock(side_effect=[2, 9, 17, 45])
        result = [frame async for frame in journal.record_stream(frames(), "q")]
        self.assertNotIn(": prev", result[0])
        self.assertTrue(result[1].startswith("id: 17\n: prev 9\ndata: "))
        self.assertTrue(result[2].startswith("id: 45\n: prev 17\ndata: "))

    async def test_does_not_record_for_unowned_or_unregistered_session(self):
        journal = SessionEventJournal(7, "tenant")
        journal.append = AsyncMock(return_value=None)
        legacy = [frame async for frame in frames()]
        streamed = [frame async for frame in journal.record_stream(frames(), "问题")]
        self.assertEqual(streamed, legacy)
        journal.append.assert_awaited_once()

    async def test_stream_close_keeps_sent_answer_and_appends_one_interruption(self):
        journal = SessionEventJournal(7, "tenant")
        journal.append = AsyncMock(side_effect=[2, 3, 4, 5])
        stream = journal.record_stream(frames(), "问题")
        await anext(stream)
        await anext(stream)
        await stream.aclose()
        calls = [call.args[2] for call in journal.append.await_args_list]
        self.assertEqual(calls[-2:], [{"type": "answer", "content": "结果"}, {"type": "interrupted"}])

    def test_branch_uses_the_exact_settled_cursor_and_full_recovered_answer(self):
        def event(i, turn, kind, **payload):
            return {"id": i, "turn_id": turn, "event": {"type": kind, **payload}}

        entries = [
            event(1, "seed", "forked", messages=[{"role": "user", "content": "older"}]),
            event(2, "a", "user", content="first"),
            event(3, "a", "answer", content="partial"),
            event(4, "a", "interrupted"),
            event(5, "a", "recovered", content="recovered answer"),
            event(6, "b", "user", content="later"),
            event(7, "b", "answer", content="later answer"),
            event(8, "b", "error"),
            event(9, "b", "finished"),
        ]
        history, preview = branch_history(entries, 5)
        self.assertIsNone(preview)
        self.assertEqual([item["content"] for item in history], ["older", "first", "recovered answer"])
        for bad in (4, 9):
            with self.assertRaises(BranchBoundaryError):
                branch_history(entries, bad)
        with self.assertRaises(KeyError):
            branch_history(entries, 10)

    def test_middle_branch_copies_prompt_but_closes_open_work_for_display(self):
        def event(i, kind, **payload):
            return {"id": i, "turn_id": "run", "event": {"type": kind, **payload}}

        entries = [
            event(1, "user", content="query"),
            event(2, "node_start", node="react_loop"),
            event(3, "tool_start", tool_name="A", call_id="a"),
            event(4, "tool_start", tool_name="B", call_id="b"),
            event(5, "tool_result", tool_name="A", call_id="a", status="success"),
            event(6, "answer", content="partial"),
            event(7, "tool_result", tool_name="B", call_id="b", status="success"),
        ]
        history, preview = branch_history(entries, 6)
        self.assertEqual(history, [{"role": "user", "content": "query"}])
        self.assertEqual(preview["partial_answer"], "partial")
        self.assertEqual(preview["activity"][-2], {
            "type": "tool_closed_at_fork", "tool_name": "B", "call_id": "b", "status": "unfinished_at_fork",
        })
        self.assertEqual(preview["activity"][-1]["node"], "react_loop")
        self.assertEqual(sum(x.get("status") == "success" for x in preview["activity"]), 1)
