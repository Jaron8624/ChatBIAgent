"""Run in an isolated backend process against real PostgreSQL, without an LLM."""
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import psycopg
from psycopg.conninfo import make_conninfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from infra.graph_checkpointer import GraphCheckpointBusy, GraphCheckpointerManager


async def verify(manager, count, prefix="load"):
    started = time.monotonic()
    ready = asyncio.Event()
    entered = 0

    async def simulate(index):
        nonlocal entered
        key = f"{prefix}:{index}"
        payload = {"state": {"index": index}, "messages": [{"role": "user", "content": key}]}
        try:
            async with asyncio.timeout(8):
                async with manager.session_lock(key):
                    entered += 1
                    if entered == count:
                        ready.set()
                    try:
                        await asyncio.wait_for(ready.wait(), 0.4)
                    except TimeoutError:
                        pass
                    if not await manager.save_session_snapshot(key, payload):
                        return "not_saved"
                    if await manager.load_session_snapshot(key) != payload:
                        return "mismatch"
                    return "ok"
        except Exception as exc:
            return type(exc).__name__

    outcomes = await asyncio.gather(*(simulate(index) for index in range(count)))
    return {"concurrency": count, "outcomes": outcomes, "seconds": time.monotonic() - started}


async def dispatch_race(manager, peer):
    from infra.session_dispatch import next_candidate
    from infra.graph_checkpointer import checkpoint_thread_id

    sid = uuid.uuid4().hex
    thread = checkpoint_thread_id(sid, 301, "probe")
    first, second = uuid.uuid4(), uuid.uuid4()
    async with manager.pool.connection() as conn, conn.transaction():
        await conn.execute("INSERT INTO nexusmind_session_registry(session_id,user_id,tenant_id,status) VALUES (%s,301,'probe','active')", (sid,))
        await conn.execute("INSERT INTO nexusmind_inbox_policy(session_id,owner_thread,background_until) VALUES (%s,%s,now()+interval '1 minute')", (sid,thread))
        for key in (first, second):
            await conn.execute("INSERT INTO nexusmind_session_inbox(owner_thread,input_id,content_type,content) VALUES (%s,%s,'text',%s)", (thread,key,b'probe'))
    choices = await asyncio.gather(next_candidate(manager), next_candidate(peer))
    heads = [c for c in choices if c]
    if len(heads) != 1 or heads[0]['input_id'] != first or heads[0]['tenant_id'] != 'probe':
        return False
    async with peer.pool.connection() as conn, conn.transaction():
        await conn.execute("UPDATE nexusmind_inbox_policy SET paused=true, poll_after=now() WHERE session_id=%s", (sid,))
    if await next_candidate(manager):
        return False
    async with manager.pool.connection() as conn, conn.transaction():
        await conn.execute("UPDATE nexusmind_inbox_policy SET paused=false WHERE session_id=%s", (sid,))
    retry = await next_candidate(peer)
    return bool(retry and retry['input_id'] == first and retry['user_id'] == 301)


async def crash_holder(schema):
    dsn = os.environ["DATABASE_URL"].replace("postgresql+asyncpg://", "postgresql://")
    manager = GraphCheckpointerManager()
    await manager.initialize(make_conninfo(dsn, options=f"-c search_path={schema}"))
    async with manager.session_lock(schema):
        print("locked", flush=True)
        await asyncio.Event().wait()


async def main():
    os.environ["NEXUSMIND_SCHEMA_BOOTSTRAP"] = "true"
    os.environ["GRAPH_CHECKPOINT_POOL_SIZE"] = "10"
    dsn = os.environ["DATABASE_URL"].replace("postgresql+asyncpg://", "postgresql://")
    schema = "capacity_" + uuid.uuid4().hex
    isolated = make_conninfo(dsn, options=f"-c search_path={schema}")
    manager = GraphCheckpointerManager()
    peer = GraphCheckpointerManager()
    report = {}
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as admin:
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            await admin.execute(f'''CREATE TABLE "{schema}".nexusmind_session_registry (
                session_id TEXT PRIMARY KEY, user_id INTEGER NOT NULL,
                tenant_id TEXT NOT NULL, status TEXT NOT NULL,
                updated_at TIMESTAMPTZ DEFAULT NOW(), deleted_at TIMESTAMPTZ)''')
            await manager.initialize(isolated)
            await peer.initialize(isolated)
            report["dispatch_exclusive_pause_retry"] = await dispatch_race(manager, peer)
            report["load"] = await verify(manager, 10)
            held = asyncio.Event()

            async def holder():
                async with manager.session_lock(schema):
                    held.set()
                    await asyncio.Event().wait()

            task = asyncio.create_task(holder())
            try:
                await asyncio.wait_for(held.wait(), 5)
                report["conflict_blocked"] = False
                try:
                    async with peer.session_lock(schema):
                        pass
                except GraphCheckpointBusy:
                    report["conflict_blocked"] = True
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            async with manager.session_lock(schema):
                report["reacquired_after_cancel"] = True
                await manager.save_session_snapshot(schema, {"state": {"version": 1}})
            await manager.close()
            await manager.initialize(isolated)
            report["recovered"] = await manager.load_session_snapshot(schema) == {"state": {"version": 1}}
            child = await asyncio.create_subprocess_exec(
                sys.executable, __file__, schema, stdout=asyncio.subprocess.PIPE)
            try:
                if await asyncio.wait_for(child.stdout.readline(), 15) != b"locked\n":
                    raise RuntimeError("lock holder failed")
                try:
                    async with peer.session_lock(schema):
                        raise AssertionError("duplicate owner")
                except GraphCheckpointBusy:
                    report["process_conflict_blocked"] = True
            finally:
                if child.returncode is None:
                    child.kill()
                await child.wait()
            async with asyncio.timeout(5):
                while True:
                    try:
                        async with peer.session_lock(schema):
                            report["after_crash"] = await peer.load_session_snapshot(schema) == {"state": {"version": 1}}
                        break
                    except GraphCheckpointBusy:
                        await asyncio.sleep(0.05)
            waves = []
            for i in range(30):
                waves.extend(await asyncio.gather(verify(manager, 5, f"a{i}"), verify(peer, 5, f"b{i}")))
            report["sustained"] = {"ok": sum(w["outcomes"].count("ok") for w in waves),
                                   "total": 300, "max_wave_seconds": max(w["seconds"] for w in waves)}
            report["sustained_passed"] = report["sustained"]["ok"] == 300
        finally:
            await peer.close()
            await manager.close()
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    print(json.dumps(report))
    if set(report.pop("load")["outcomes"]) != {"ok"} or not all(report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        import re
        if not re.fullmatch("capacity_[a-f0-9]{32}", sys.argv[1]):
            raise ValueError("invalid schema")
        asyncio.run(crash_holder(sys.argv[1]))
    else:
        asyncio.run(main())
