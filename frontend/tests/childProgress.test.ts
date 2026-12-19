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
