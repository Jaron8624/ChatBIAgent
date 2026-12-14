"""Paid isolated SSE experiment. Run in a disposable deployment with demo identity enabled."""
import asyncio
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time
import uuid

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from northwind_probe import scalar

NEW = [
    ('有几位读者没有借阅记录？', 'select count(*) from readers where id not in (select reader_id from loans)'),
    ('东馆有几笔尚未归还的借阅？', "select count(*) from loans l join readers r on r.id=l.reader_id where branch='东馆' and returned_at is null"),
    ('2025 年有多少位不同读者借过书？', "select count(distinct reader_id) from loans where substr(borrowed_at,1,4)='2025'"),
]
PAIRS = ['分别统计 Olist 订单总数和评价总数', '分别查询 Olist 评价数量和订单数量']
FIELD = [
    ('体重没有记录的企鹅有多少只？', 'select count(*)-count(body_mass_g) from penguins'),
    ('Biscoe 岛记录了几个不同的企鹅物种？', "select count(distinct species) from penguins where island='Biscoe'"),
    ('体重大于 5000 克的雄性 Gentoo 企鹅有几只？', "select count(*) from penguins where species='Gentoo' and sex='MALE' and body_mass_g>5000"),
    ('Adelie 企鹅的最大鳍长是多少毫米？', "select max(flipper_length_mm) from penguins where species='Adelie'"),
]


def field_snapshot(folder, source):
    # https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv
    if hashlib.sha256(source.read_bytes()).hexdigest() != 'e07636bd8af74260099ea2f8678e2eabbf35def579940cc76f67061ee16c06c1':
        raise ValueError('different dataset')
    db = folder / 'field.sqlite'
    ddl = ('create table penguins(species text,island text,bill_length_mm real,bill_depth_mm real,'
           'flipper_length_mm integer,body_mass_g integer,sex text)')
    with sqlite3.connect(db) as conn, source.open(encoding='utf8') as fp:
        rows = csv.reader(fp)
        columns = next(rows)
        conn.execute(ddl)
        conn.executemany('insert into penguins values(?,?,?,?,?,?,?)',
                         ([v or None for v in row] for row in rows))
        enums = {c: [r[0] for r in conn.execute(
            f'SELECT DISTINCT {c} FROM penguins WHERE {c} IS NOT NULL ORDER BY 1 LIMIT 13')]
            for c in ('species','island','sex')}
    registry = folder / 'registry.json'
    registry.write_text(json.dumps(dict(domains={'field': dict(aliases=['Field','企鹅'],
        catalog_names=['Field'],tables=['penguins'],description='企鹅观测',sql_guidance='SQLite')},
        tables={'penguins':dict(columns=columns,ddl=ddl,joins=[],enum_values=enums)})))
    os.environ['CHATBI_SCHEMA_REGISTRY'] = str(registry)
    return db


def prepare(folder):
    db = folder / 'library.sqlite'
    with sqlite3.connect(db) as conn:
        conn.executescript("""
        create table readers(id integer primary key, branch text);
        create table loans(id integer primary key, reader_id integer not null references readers(id),
                           borrowed_at text, returned_at text);
        insert into readers values (1,'东馆'),(2,'西馆'),(3,'东馆'),(4,'西馆'),(5,'西馆'),(6,'西馆');
        insert into loans values (1,1,'2025-02-01',null),(2,1,'2025-01-12','2025-02-08'),
          (3,2,'2024-12-31',null),(4,3,'2025-03-11',null),(5,1,'2024-09-10',null);
        """)
        tables = {name: dict(columns=[x[1] for x in conn.execute(f'pragma table_info({name})')],
                             ddl=ddl, joins=['readers.id = loans.reader_id'])
                  for name, ddl in conn.execute("select name,sql from sqlite_master where type='table'")}
    registry = folder / 'registry.json'
    registry.write_text(json.dumps(dict(domains={'library': dict(aliases=['Library','借阅'],
        catalog_names=['Library'], tables=list(tables), description='图书馆借阅', sql_guidance='SQLite')},
        tables=tables)))
    os.environ['CHATBI_SCHEMA_REGISTRY'] = str(registry)
    return db


async def run(mode, folder, out):
    os.environ.update(MAINTENANCE_ENABLED='false', SESSION_BACKGROUND_QUEUE_ENABLED='false',
                      UPLOAD_WORKER_MODE='external', ORCHESTRATOR_CATALOG_SCHEMA_PROMPT='true')
    os.environ.pop('CHATBI_SCHEMA_REGISTRY', None)
    library = mode == 'library'
    db = prepare(folder) if library else ROOT / 'data/olist.sqlite'
    from tools import sql_executor
    if mode == 'field':
        db = field_snapshot(folder, Path(os.environ['PENGUINS_CSV']))
    if library or mode == 'field':
        sql_executor._OLIST_DB_PATH = str(db)
        sql_executor._CHINOOK_DB_PATH = str(folder / 'none')
    from core.orchestrator import Orchestrator
    from infra.graph_checkpointer import GraphCheckpointerManager, checkpoint_thread_id
    from main import app
    routes = {}
    original = Orchestrator._route_decision
    def observe(self, state):
        route = original(self, state)
        if route == 'coordinate' and mode == 'single':
            route = 'react'
        routes[state['session_id']] = route
        return route
    Orchestrator._route_decision = observe
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning'))
    task = asyncio.create_task(server.serve())
    reader = GraphCheckpointerManager()
    failures = 0
    try:
        async with asyncio.timeout(50):
            while not server.started:
                if task.done():
                    raise RuntimeError('startup failed')
                await asyncio.sleep(.1)
        port = server.servers[0].sockets[0].getsockname()[1]
        await reader.initialize()
        conn = sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True)
        conn.execute('pragma query_only=on')
        if mode in ('field', 'library'):
            cases = [(f'数据库 {mode.title()}（SQLite）。'+q+'请只输出一个整数。',[scalar(conn,sql)])
                     for q,sql in (FIELD if mode == 'field' else NEW)]
        else:
            cases = [(q,[scalar(conn,'select count(*) from '+name) for name in
                         ('olist_orders_dataset','olist_order_reviews_dataset')]) for q in PAIRS]
        headers = {'x-user-id':'9192362','x-tenant-id':'default','x-user-role':'admin'}
        with out.open('x') as log, conn:
            async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{port}',headers=headers, timeout=65) as client:
                for query, expected in cases:
                    sid = 'variant-'+uuid.uuid4().hex
                    row = dict(query=query, expected=expected, answer='', sql=[], finished=False, correct=False)
                    start = time.monotonic()
                    try:
                        async with asyncio.timeout(65):
                            async with client.stream('POST','/chat/orchestrate/stream',json=dict(query=query,session_id=sid)) as r:
                                r.raise_for_status()
                                async for line in r.aiter_lines():
                                    if line.startswith('data:'):
                                        event = json.loads(line[5:])
                                        if event['type']=='answer':
                                            row['answer'] += event.get('content','')
                                        elif event['type']=='finished':
                                            sid = event['session_id']
                                            row['finished'] = True
                                        elif event['type']=='error':
                                            row['failed'] = True
                        snap = await reader.load_session_snapshot(checkpoint_thread_id(sid,9192362,'default'))
                        if not snap or (snap['session_id'],snap['user_id'],snap['tenant_id']) != (sid,9192362,'default'):
                            raise ValueError('missing scoped evidence')
                        row['route'] = routes.get(sid)
                        values = set()
                        for ev in snap['state']['last_execution_evidence']['tool_events']:
                            if ev['status']=='success' and ev['tool_name'] in ('execute_sql','execute_sql_guarded'):
                                data = ev.get('result')
                                if isinstance(data,str):
                                    data = json.loads(data)
                                sql = data.get('sql') or ev['arguments']['sql']
                                row['sql'].append(sql)
                                rows = conn.execute(sql).fetchmany(2)
                                if len(rows)==1 and data.get('rows')==[list(rows[0])]:
                                    values.update(rows[0])
                        answer = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', row['answer'].replace('**',''))
                        row['route'] = routes.get(sid)
                        text_ok = (answer.strip().rstrip('。.') == str(expected[0]) if len(expected)==1 else
                            all(re.search(label+r'[^0-9]{0,20}'+str(value)+r'(?!\d)',answer)
                                for label,value in zip(('订单','评价'),expected)))
                        row['correct'] = (row['finished'] and not row.get('failed') and set(expected)<=values
                                          and bool(text_ok) and row['route']==('coordinate' if mode=='multi' else 'react'))
                    except Exception as exc:
                        row['error'] = type(exc).__name__
                        row['line'] = exc.__traceback__.tb_lineno
                    row['seconds'] = time.monotonic()-start
                    print(json.dumps(row,ensure_ascii=False),file=log,flush=True)
                    print(row['correct'],row.get('route'),round(row['seconds'],2),flush=True)
                    failures += int(not row['correct'])
    finally:
        server.should_exit = True
        await task
        await reader.close()
    return failures


if __name__ == '__main__':
    mode, output = sys.argv[1:]
    if mode not in {'library','single','multi','field'}:
        raise ValueError(mode)
    with tempfile.TemporaryDirectory() as directory:
        sys.exit(asyncio.run(run(mode,Path(directory),Path(output))))
