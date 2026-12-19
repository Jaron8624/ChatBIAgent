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
