import {test} from 'node:test'
import assert from 'node:assert/strict'
import { streamChat, type StreamEvent } from '../src/lib/api.ts'

const body = {query:'orders', session_id:'client', messages:[], user_id:7}
const first = 'id: 5\ndata: {"type":"session","run_id":"r","session_id":"server","durable":true}\n\n'
const row = (id:number, type:string, turn_id='r') => ({id,turn_id,event:{type}})
function setup(pages: ReturnType<typeof row>[][], extra='') {
  const seen: StreamEvent[] = []
  const urls: string[] = []
  globalThis.fetch = async (url, init) => {
    urls.push(String(url))
    if(init?.method==='POST') return new Response(first+extra)
    const events=pages.shift() || []
    return Response.json({events,has_more:pages.length>0})
  }
  return {seen,urls,run:(signal?:AbortSignal)=>streamChat(body,e=>seen.push(e),signal)}
}
const original=globalThis.fetch
test.afterEach(()=>{globalThis.fetch=original})
test('paged reconnect accepts sparse ids, ignores replay and ends exactly once',async()=>{
  const {seen,urls,run}=setup([[row(5,'session'),row(11,'answer')],[row(11,'answer'),row(32,'finished'),row(34,'answer','other')]])
  await run()
  assert.deepEqual(seen.map(x=>x.id),[5,11,32])
  assert.deepEqual(urls.slice(1),['/api/session/server/events?after=5','/api/session/server/events?after=11'])
})
test('interrupted journal does not report completion',async()=>{
  const {seen,run}=setup([[row(9,'interrupted')]])
  await run()
  assert.deepEqual(seen.map(e=>e.type),['session','error'])
})
test('a new turn or another session envelope cannot supply missing text',async()=>{
  for(const e of [row(6,'answer','another'),row(7,'session')]){
    const {seen,run}=setup([[e]])
    await assert.rejects(run(),/本轮记录/)
    assert.equal(seen.length,1)
  }
})
test('stop during retry does not poll again',async()=>{
  const c=new AbortController()
  const {urls,run}=setup([])
  const request=run(c.signal)
  setTimeout(()=>c.abort(),30)
  await request
  assert.equal(urls.length,2)
})
test('permission denial is terminal',async()=>{
  const {urls,run}=setup([])
  const fetch=globalThis.fetch
  let reads=0
  globalThis.fetch=async(u,i)=> i?.method==='POST'?fetch(u,i):(reads++, new Response('',{status:404}))
  await assert.rejects(run(),/404/)
  assert.equal(reads,1)
  assert.equal(urls.length,1)
})

import {followTurn} from '../src/lib/api.ts'
const follow = {run_id:'r',after:5}
test('reopened chat reads pages in order and never submits or follows the next turn',async()=>{
  const {urls,seen}=setup([[row(6,'node_start'),row(9,'answer')],[row(9,'answer'),row(21,'finished'),row(23,'user','other')]])
  await followTurn('server',follow,e=>seen.push(e),new AbortController().signal)
  assert.deepEqual(seen.map(e=>e.id),[6,9,21])
  assert.deepEqual(urls,['/api/session/server/events?after=5','/api/session/server/events?after=9'])
})
test('follow stops on interruption without claiming success',async()=>{
  const {seen}=setup([[row(10,'interrupted'),row(11,'finished')]])
  await followTurn('server',follow,e=>seen.push(e),new AbortController().signal)
  assert.deepEqual(seen.map(e=>e.type),['error'])
})
test('follow rejects a different turn or another stream of the same run',async()=>{
  for(const entry of [row(6,'answer','other'),row(6,'session')]){
    const {seen}=setup([[entry]])
    await assert.rejects(followTurn('server',follow,e=>seen.push(e),new AbortController().signal),/任务已切换/)
    assert.equal(seen.length,0)
  }
})
test('stop while following cancels the wait and never submits',async()=>{
  const {urls}=setup([])
  const c=new AbortController()
  const pending=followTurn('server',follow,()=>{},c.signal)
  setTimeout(()=>c.abort(),20)
  await assert.rejects(pending,{name:'AbortError'})
  assert.deepEqual(urls,['/api/session/server/events?after=5'])
})
