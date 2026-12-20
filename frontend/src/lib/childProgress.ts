const workers: Record<string, string> = {
  data_worker: '查询数据', schema_worker: '读取表结构', memory_worker: '查找记忆',
  react_loop: '推理与工具调用', nl_compile: '编译查询',
}
const outcomes: Record<string, string> = {
  timeout: '已超时', cancelled: '已取消', failed: '失败', unavailable: '不可用',
  restored: '已恢复', success: '成功',
}

export function progressName(node: string) {
  const match = /^child:([1-9][0-9]*):([a-z_]+)$/.exec(node)
  return match ? `子任务 ${match[1]} · ${workers[match[2]] || match[2]}` : node
}

export function progressStatus(node: string, status?: string) {
  if (!status || !node.startsWith('child:')) return status
  return outcomes[status] || status
}

export type Step = {
  node: string
  status: 'start' | 'complete' | 'error'
  outcome?: string
  latencyMs?: number
  callId?: string
}

export function mergeTool(steps: Step[], event: {
  type: string; call_id?: string; tool_name?: string; child_number?: number
  status?: string; duration_ms?: number | null
}) {
  if (!event.call_id || !['tool_start', 'tool_result'].includes(event.type)) return false
  const idx = steps.findIndex(s => s.callId === event.call_id)
  const previous = steps[idx]
  const done = event.type === 'tool_result'
  if (previous && (!done || previous.status !== 'start')) return false
  const label = event.child_number ? `子任务 ${event.child_number} · ` : ''
  const ok = event.status === 'success'
  const row: Step = {
    node: previous?.node ?? label + (event.tool_name || '调用工具'),
    callId: event.call_id,
    status: !done ? 'start' : ok ? 'complete' : 'error',
    outcome: !done ? undefined : ok ? '成功' : event.status === 'uncertain' ? '结果待核实' : '失败',
    latencyMs: event.duration_ms ?? undefined,
  }
  if (previous) steps[idx] = row
  else steps.push(row)
  return true
}

export function endProgress(steps: Step[], aborted: boolean): Step[] {
  return steps.map(s => s.status === 'start'
    ? { ...s, status: 'error', outcome: aborted ? '已停止接收，结果待核实' : '结果待核实' }
    : s)
}
