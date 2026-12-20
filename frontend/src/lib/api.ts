/** API 客户端 — 通过 Vite 代理转发到后端 :8000 */

const BASE = '/api'

export interface ApiCtx {
  userId: number
  role: string
}

let ctx: ApiCtx = { userId: 1, role: 'guest' }

export function setApiContext(c: Partial<ApiCtx>) {
  ctx = { ...ctx, ...c }
}

export function getApiContext() {
  return ctx
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    'X-User-Id': String(ctx.userId),
    'X-User-Role': ctx.role,
    ...(init?.headers as Record<string, string>),
  }
  const res = await fetch(`${BASE}${path}`, { ...init, headers })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail || JSON.stringify(body)
    } catch {
      /* ignore */
    }
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) => request<T>(path, { signal }),
  post: <T>(path: string, body?: unknown) =>
    request<T>(path, {
      method: 'POST',
      body: body === undefined ? undefined : JSON.stringify(body),
    }),
  del: <T>(path: string) => request<T>(path, { method: 'DELETE' }),
}

/** SSE 流式对话：POST /chat/orchestrate/stream */
export interface StreamEvent {
  type: string
  id?: number
  content?: string
  intent?: string
  confidence?: number
  latency_ms?: number
  node?: string
  preview?: string
  tools_called?: number
  iterations?: number
  subtasks?: number
  steps?: number
  passed?: boolean
  error?: string
  spans?: Record<string, unknown>[]
  model_used?: string
  session_id?: string
  durable?: boolean
  run_id?: string
  option?: Record<string, unknown>
  call_id?: string
  child_number?: number
  duration_ms?: number | null
  tool_name?: string
  status?: string
  branch_preview?: {
    partial_answer: string
    activity: { type: string; call_id?: string; tool_name?: string; node?: string; status?: string }[]
  } | null
}

export interface SessionEventPage {
  version: 1
  events: { id: number; turn_id: string; created_at: string; event: StreamEvent }[]
  after: number
  has_more: boolean
}

export function replaySessionEvents(sessionId: string, after = 0, signal?: AbortSignal) {
  return api.get<SessionEventPage>(`/session/${encodeURIComponent(sessionId)}/events?after=${after}`, signal)
}

export async function streamChat(
  body: {
    query: string
    user_id: number
    session_id: string
    knowledge_base_id?: string
    queued_input_id?: string
    messages: { role: string; content: string }[]
  },
  onEvent: (evt: StreamEvent) => void,
  signal?: AbortSignal,
) {
  const identity = { ...ctx }
  const res = await fetch(`${BASE}/chat/orchestrate/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-User-Id': String(ctx.userId),
      'X-User-Role': ctx.role,
    },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) {
    throw new Error(`流式请求失败: ${res.status}`)
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  let cursor = 0
  let session = ''
  let turn = ''
  let terminal = false
  const changed = () => ctx.userId !== identity.userId || ctx.role !== identity.role
  const apply = (event: StreamEvent, id: number) => {
    if (changed()) throw new Error('账号已切换，已停止接收旧会话。')
    if (terminal || signal?.aborted || (id && id <= cursor)) return
    if (id) cursor = id
    if (event.type === 'session' && event.durable && id && event.run_id && event.session_id) {
      session = event.session_id
      turn = event.run_id
    }
    if (event.type === 'interrupted') {
      terminal = true
      onEvent({ type: 'error', content: '任务已中断，已保留收到的内容。请在会话中查看恢复状态。' })
      return
    }
    terminal = event.type === 'finished'
    onEvent(id ? { ...event, id } : event)
  }

  async function refill(until?: number) {
    const deadline = AbortSignal.timeout(12000)
    const stop = signal ? AbortSignal.any([signal, deadline]) : deadline
    let retries = 0
    while (!terminal && !stop.aborted && !changed()) {
      let page: SessionEventPage | undefined
      try {
        page = await replaySessionEvents(session, cursor, stop)
      } catch (error) {
        if (stop.aborted || /^4\d\d:/.test(String((error as Error).message))) throw error
      }
      if (changed() || stop.aborted) break
      const prior = cursor
      for (const row of page?.events || []) {
        if (!Number.isSafeInteger(row.id)) throw new Error('事件编号无效')
        if (row.id <= cursor) continue
        // A resumed run may reuse the run ID. Never consume a new session envelope.
        if (row.turn_id !== turn || ['session', 'user', 'forked'].includes(row.event.type)
            || (until && row.id > until)) throw new Error('本轮记录不完整，已停止补读。')
        apply(row.event, row.id)
        if (terminal || cursor === until) return
      }
      if (page?.has_more && cursor > prior) continue
      if (retries >= 10) break
      await new Promise<void>(resolve => {
        const done = () => {
          clearTimeout(timer)
          stop.removeEventListener('abort', done)
          resolve()
        }
        const timer = setTimeout(done, Math.min(1600, 200 * 2 ** retries++))
        stop.addEventListener('abort', done, { once: true })
      })
    }
    if (!terminal && !signal?.aborted) throw new Error('暂时无法补齐本轮记录，请打开会话查看进度。')
  }

  const deliver = async (part: string) => {
    const lines = part.split('\n')
    const line = lines.find(l => l.startsWith('data: '))
    if (!line || terminal || signal?.aborted) return
    let event: StreamEvent
    try { event = JSON.parse(line.slice(6)) } catch { return }
    const raw = Number(lines.find(l => l.startsWith('id: '))?.slice(4))
    const id = Number.isSafeInteger(raw) && raw > 0 ? raw : 0
    if (id && id <= cursor) return
    const prev = Number(lines.find(l => l.startsWith(': prev '))?.slice(7))
    if (session && id && Number.isSafeInteger(prev) && prev > cursor) await refill(prev)
    apply(event, id)
  }
  try {
    while (!terminal) {
      let chunk: ReadableStreamReadResult<Uint8Array>
      try { chunk = await reader.read() } catch (error) {
        if (!session || signal?.aborted) throw error
        buf = ''
        break
      }
      if (chunk.done) break
      buf += decoder.decode(chunk.value, { stream: true })
      const parts = buf.split('\n\n')
      buf = parts.pop() || ''
      for (const part of parts) await deliver(part)
    }
    buf += decoder.decode()
    if (buf.trim()) await deliver(buf)
    if (session && !terminal && !signal?.aborted) await refill()
  } finally {
    reader.cancel().catch(() => {})
  }
}
