import asyncio
import sys
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from infra.graph_checkpointer import GraphCheckpointerManager


class Pool:
    def __init__(self):
        self.conn = AsyncMock()
        self.conn.execute.return_value.fetchone.return_value = {"locked": True}
        self.slot = asyncio.Semaphore(1)

    @asynccontextmanager
    async def connection(self):
        async with self.slot:
            yield self.conn


class CheckpointCapacity(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = GraphCheckpointerManager()
        self.manager.pool = Pool()
        self.manager.execution_pool = Pool()
        self.manager.snapshot_pool = Pool()

    async def test_nested_locks_leave_io_available(self):
        async with asyncio.timeout(1):
            async with self.manager.session_lock("session"):
                async with self.manager.session_lock("session:snapshot"):
                    await self.manager.touch_thread("session")
        self.assertEqual(self.manager.pool.conn.execute.await_count, 1)
        self.assertEqual(self.manager.execution_pool.conn.execute.await_count, 2)
        self.assertEqual(self.manager.snapshot_pool.conn.execute.await_count, 2)

    async def test_cancelled_unlock_discards_connection(self):
        connection = self.manager.execution_pool.conn
        with self.assertRaises(asyncio.CancelledError):
            async with self.manager.session_lock("session"):
                connection.execute.side_effect = asyncio.CancelledError()
        connection.close.assert_awaited_once()
