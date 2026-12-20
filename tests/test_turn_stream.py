import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from infra.session_inbox import background_dispatch
from infra.turn_stream import followable_stream, require_grant

START = 'id: 2\ndata: {"type":"session","session_id":"sess_test","durable":true,"run_id":"abc"}\n\n'


class TurnTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.inbox = SimpleNamespace(session_id="sess_test", background_generation=AsyncMock(return_value=0))
        self.closed = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = []
        self.flag = patch("infra.turn_stream.background_queue_enabled", return_value=True)
        self.flag.start()
        self.addCleanup(self.flag.stop)

    async def frames(self, start=START):
        try:
            self.calls.append(background_dispatch.get())
            yield start
            await self.release.wait()
            self.calls.append("done")
            yield 'data: {"type":"finished"}\n\n'
        finally:
            self.closed.set()

    async def detach(self, start=START):
        stream = followable_stream(self.frames(start), self.inbox, 0, interval=.01)
        self.assertEqual(await anext(stream), start)
        await stream.aclose()

    async def test_disconnect_keeps_single_read_only_job(self):
        await self.detach()
        self.release.set()
        await asyncio.wait_for(self.closed.wait(), 1)
        self.assertEqual(self.calls, [True, "done"])
        self.assertFalse(background_dispatch.get())

    async def test_no_verified_start_no_continuation(self):
        await self.detach(START.replace("sess_test","wrong"))
        await asyncio.wait_for(self.closed.wait(), 1)
        self.assertEqual(self.calls,[True])

    async def test_pause_then_immediate_resume_still_cancels(self):
        await self.detach()
        self.inbox.background_generation.return_value = 1
        await asyncio.wait_for(self.closed.wait(),1)
        self.assertEqual(self.calls,[True])

    async def test_expired_grant_denied(self):
        self.inbox.background_generation.return_value = None
        with self.assertRaises(PermissionError):
            await require_grant(self.inbox)
