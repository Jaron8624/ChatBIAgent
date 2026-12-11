import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from infra.session_events import SessionEventJournal


async def frames():
    for event in ({"type": "session", "session_id": "canonical", "run_id": "server-run"},
                  {"type": "answer", "content": "结果"}, {"type": "finished"}):
        yield f"data: {json.dumps(event)}\n\n"


class SessionEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_records_the_user_message_and_public_events_under_server_session(self):
        journal = SessionEventJournal(7, "tenant")
        journal.append = AsyncMock(side_effect=[2, 3, 4, 5])
        streamed = [frame async for frame in journal.record_stream(frames(), "问题")]
        self.assertEqual([frame.splitlines()[0] for frame in streamed], ["id: 3", "id: 4", "id: 5"])
        calls = [call.args for call in journal.append.await_args_list]
        self.assertEqual({args[0] for args in calls}, {"canonical"})
        self.assertEqual({args[1] for args in calls}, {"server-run"})
        self.assertEqual([args[2]["type"] for args in calls], ["user", "session", "answer", "finished"])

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
