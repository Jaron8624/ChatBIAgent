import { test } from 'node:test'
import assert from 'node:assert/strict'
import {progressName, progressStatus} from '../src/lib/childProgress.ts'

test('parallel workers retain their original identities in reverse completion order', () => {
  assert.deepEqual([2, 1].map(i => progressName(`child:${i}:data_worker`)), ['子任务 2 · 查询数据', '子任务 1 · 查询数据'])
  assert.equal(progressName('child:1:react_loop'), '子任务 1 · 推理与工具调用')
  assert.equal(progressName('coordinate'), 'coordinate')
})
test('restore and timeout only translate within child events', () => {
  assert.equal(progressStatus('child:2:data_worker', 'restored'), '已恢复')
  assert.equal(progressStatus('child:1:data_worker', 'timeout'), '已超时')
  assert.equal(progressStatus('coordinate', 'success'), 'success')
})

import {mergeTool, endProgress, type Step} from '../src/lib/childProgress.ts'
test('tool completion is paired by id and cannot be reopened by a replay', () => {
  const steps: Step[] = []
  const start = {type:'tool_start', tool_name:'query', child_number:2, call_id:'a'}
  mergeTool(steps,start)
  mergeTool(steps,{...start, call_id:'b'})
  mergeTool(steps,{type:'tool_result',call_id:'b',status:'success',duration_ms:0})
  assert.equal(mergeTool(steps,{...start,call_id:'b'}),false)
  assert.equal(steps.length,2)
  assert.equal(steps[1].node,'子任务 2 · query')
  assert.equal(steps[1].latencyMs,0)
  assert.deepEqual(endProgress(steps,false).map(s => s.outcome),['结果待核实','成功'])
  assert.match(endProgress(steps,true)[0].outcome!,/已停止接收/)
})
