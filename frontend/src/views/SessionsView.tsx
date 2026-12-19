import { progressName, progressStatus } from '../lib/childProgress'
import { useEffect, useRef, useState } from 'react'
import { api, replaySessionEvents, type SessionEventPage } from '../lib/api'
import { Card, Empty, Loading, Tag, fmtTime } from '../components/ui'

interface SessionItem {
  session_id: string
  summary: string
  token_count: number
  updated_at: string
  message_count: number
  run_status?: string
  recoverable?: boolean
}

interface ResumedMsg {
  role: string
  content: string
}

const middleBranchEvents = new Set(['user', 'intent', 'node_start', 'node_complete', 'tool_start', 'tool_result', 'answer'])

const eventLabels: Record<string, string> = {
  user: '用户提问', session: '会话建立', intent: '识别问题', node_start: '开始', node_complete: '完成',
  answer: '回答', chart: '图表', tool_start: '调用工具', tool_result: '工具结果', trace: '执行追踪', done: '图执行完成',
  tool_closed_at_fork: '工具在分支处结束（未完成）', node_closed_at_fork: '步骤在分支处结束',
  forked: '分支起点', finished: '本轮结束', error: '执行异常', recovered: '恢复结果', interrupted: '本轮中断',
}

function SessionTimeline({ sessionId, onContinue }: {
  sessionId: string
  onContinue: (session: { session_id: string; messages: ResumedMsg[] }) => void
}) {
  const [page, setPage] = useState<SessionEventPage | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [branching, setBranching] = useState(false)
  const branchRequest = useRef<{ eventId: number; key: string } | null>(null)
  const createBranch = async (eventId: number) => {
    const attempt = branchRequest.current?.eventId === eventId
      ? branchRequest.current : { eventId, key: crypto.randomUUID() }
    branchRequest.current = attempt
    setBranching(true)
    setError('')
    try {
      const child = await api.post<{ session_id: string; messages: ResumedMsg[] }>(
        `/session/${encodeURIComponent(sessionId)}/branches`,
        { event_id: eventId, request_id: attempt.key },
      )
      branchRequest.current = null
      onContinue(child)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBranching(false)
    }
  }
  useEffect(() => {
    const controller = new AbortController()
    replaySessionEvents(sessionId, 0, controller.signal).then(setPage).catch((e: Error) => {
      if (!controller.signal.aborted) setError(e.message)
    })
    return () => controller.abort()
  }, [sessionId])

  const loadMore = async () => {
    if (!page) return
    setLoading(true)
    try {
      const next = await replaySessionEvents(sessionId, page.after)
      setPage({ ...next, events: [...page.events, ...next.events] })
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const rows: SessionEventPage['events'] = []
  const turnState = new Map<string, { answered: boolean; failed: boolean }>()
  const branchable = new Set<number>()
  for (const entry of page?.events ?? []) {
    const { type, content } = entry.event
    if (type === 'user') turnState.set(entry.turn_id, { answered: false, failed: false })
    const turn = turnState.get(entry.turn_id)
    if (turn) {
      if (type === 'answer' && content?.trim()) turn.answered = true
      if (type === 'error' || type === 'interrupted') turn.failed = true
      if ((!turn.failed && (middleBranchEvents.has(type) || (type === 'finished' && turn.answered))) ||
          (type === 'recovered' && content?.trim())) branchable.add(entry.id)
    }
    const previous = rows[rows.length - 1]
    if (entry.event.type === 'answer' && previous?.event.type === 'answer' && previous.turn_id === entry.turn_id) {
      previous.event.content = (previous.event.content || '') + (entry.event.content || '')
      previous.id = entry.id
      previous.created_at = entry.created_at
    } else {
      rows.push({ ...entry, event: { ...entry.event } })
    }
  }

  return <details style={{ marginTop: 12 }}>
    <summary>回放执行事件{page ? `（${page.events.length}）` : ''}</summary>
    {error && <p role="alert">{error}</p>}
    {page && !page.events.length && <p>这段会话没有可回放的执行事件。</p>}
    {page?.events.length ? <ol style={{ maxHeight: 360, overflowY: 'auto', paddingLeft: 26 }}>
      {rows.map(({ id, created_at, event }) => <li key={id} style={{ marginBottom: 6 }}>
        <time>{fmtTime(created_at)}</time>{' '}
        <strong>{eventLabels[event.type] || event.type}</strong>{' '}
        {progressName(event.node || '') || event.tool_name || event.intent || ''}
        {event.status && ` · ${progressStatus(event.node || '', event.status)}`}
        {event.latency_ms != null && ` · ${Math.round(event.latency_ms)} ms`}
        {branchable.has(id) &&
          <button type="button" className="btn small" disabled={branching}
            onClick={() => void createBranch(id)}>从此处创建分支</button>}
        {event.content && <div style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{event.content}</div>}
        {event.branch_preview && <details>
          <summary>轮中分支的执行快照</summary>
          {event.branch_preview.partial_answer && <p>
            分支前的回答片段：{event.branch_preview.partial_answer}
          </p>}
          {event.branch_preview.activity.length > 0 && <ul>
            {event.branch_preview.activity.map((item, index) => <li key={index}>
              {eventLabels[item.type] || item.type} {item.tool_name || item.node || ''}
            </li>)}
          </ul>}
        </details>}
      </li>)}
    </ol> : null}
    {page?.has_more && <button className="btn small" disabled={loading} onClick={loadMore}>加载更多</button>}
  </details>
}

export default function SessionsView({
  onContinue,
  filter = '',
}: {
  onContinue: (session: { session_id: string; messages: ResumedMsg[] }) => void
  filter?: string
}) {
  const [sessions, setSessions] = useState<SessionItem[] | null>(null)
  const [error, setError] = useState('')
  const [resumed, setResumed] = useState<{ session_id: string; messages: ResumedMsg[]; summary: string } | null>(null)

  const load = () => {
    api
      .get<{ sessions: SessionItem[] }>('/session/list?limit=30')
      .then((r) => setSessions(r.sessions || []))
      .catch((e) => setError((e as Error).message))
  }

  useEffect(load, [])

  const resume = async (sid: string) => {
    try {
      const r = await api.post<{ session_id: string; messages: ResumedMsg[]; summary: string }>(
        '/session/resume',
        { session_id: sid },
      )
      setResumed(r)
    } catch (e) {
      alert((e as Error).message)
    }
  }

  const remove = async (sid: string) => {
    if (!confirm(`确定删除会话 ${sid}？`)) return
    try {
      await api.del(`/session/${encodeURIComponent(sid)}`)
      if (resumed?.session_id === sid) setResumed(null)
      load()
    } catch (e) {
      alert((e as Error).message)
    }
  }

  const recover = async (sid: string) => {
    try {
      const result = await api.post<{ final_response: string }>(
        '/session/recover',
        { session_id: sid },
      )
      setResumed((previous) => {
        if (!previous || previous.session_id !== sid) return previous
        const last = previous.messages[previous.messages.length - 1]
        if (last?.role === 'assistant' && last.content === result.final_response) return previous
        return {
          ...previous,
          messages: [...previous.messages, { role: 'assistant', content: result.final_response }],
        }
      })
      load()
    } catch (e) {
      alert((e as Error).message)
    }
  }

  if (error) return <div className="error-text">加载失败：{error}</div>
  if (!sessions) return <Loading text="加载会话列表" />
  const keyword = filter.trim().toLocaleLowerCase()
  const visibleSessions = sessions.filter((session) =>
    !keyword || [session.session_id, session.summary].some((text) => text?.toLocaleLowerCase().includes(keyword)))

  return (
    <div className="session-grid">
      <Card
        title="会话列表"
        hint={keyword ? `最近 30 条会话中匹配「${filter}」` : '最近 30 条会话'}
        actions={
          <button className="btn small" onClick={load}>
            刷新
          </button>
        }
      >
        {visibleSessions.length === 0 ? (
          <Empty text={keyword ? '没有匹配的会话' : '暂无会话'} />
        ) : (
          visibleSessions.map((s) => (
            <div
              key={s.session_id}
              style={{
                border: '1px solid var(--border)',
                borderRadius: 8,
                padding: '10px 14px',
                marginBottom: 8,
                background: 'var(--bg-2)',
                cursor: 'pointer',
              }}
              onClick={() => resume(s.session_id)}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                <code style={{ fontSize: 11.5, color: 'var(--accent)' }}>{s.session_id}</code>
                <Tag color="gray">{s.message_count} 条消息</Tag>
                <Tag color="blue">{s.token_count} tokens</Tag>
                {(s.run_status === 'interrupted' || s.run_status === 'running') && <Tag color="yellow">待恢复</Tag>}
                <span style={{ flex: 1 }} />
                <span style={{ fontSize: 11, color: 'var(--text-2)' }}>{fmtTime(s.updated_at)}</span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-1)', display: 'flex', alignItems: 'center', gap: 8 }}>
                <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {s.summary || '（无摘要）'}
                </span>
                {s.recoverable && (
                  <button
                    className="btn small"
                    onClick={(e) => {
                      e.stopPropagation()
                      recover(s.session_id)
                    }}
                  >
                    恢复执行
                  </button>
                )}
                <button
                  className="btn small danger"
                  onClick={(e) => {
                    e.stopPropagation()
                    remove(s.session_id)
                  }}
                >
                  删除
                </button>
              </div>
            </div>
          ))
        )}
      </Card>

      <Card title={resumed ? `会话回放 — ${resumed.session_id}` : '会话回放'} hint="点击左侧会话查看完整消息历史">
        {!resumed ? (
          <Empty text="← 选择一个会话进行恢复回放" />
        ) : (
          <>
            {resumed.summary && (
              <div
                style={{
                  border: '1px solid rgba(171,125,248,0.3)',
                  background: 'rgba(171,125,248,0.06)',
                  borderRadius: 8,
                  padding: '10px 12px',
                  marginBottom: 12,
                  fontSize: 12,
                  color: 'var(--text-1)',
                }}
              >
                <div style={{ color: 'var(--purple)', fontSize: 11, marginBottom: 4 }}>压缩摘要</div>
                {resumed.summary}
              </div>
            )}
            <div style={{ maxHeight: 520, overflowY: 'auto' }}>
              {resumed.messages.map((m, i) => (
                <div
                  key={i}
                  style={{
                    marginBottom: 10,
                    display: 'flex',
                    gap: 8,
                  }}
                >
                  <Tag color={m.role === 'user' ? 'gray' : m.role === 'assistant' ? 'blue' : 'purple'}>
                    {m.role}
                  </Tag>
                  <div
                    style={{
                      flex: 1,
                      fontSize: 12.5,
                      color: 'var(--text-1)',
                      background: 'var(--bg-2)',
                      borderRadius: 6,
                      padding: '8px 10px',
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                      maxHeight: 160,
                      overflow: 'auto',
                    }}
                  >
                    {typeof m.content === 'string' ? m.content : JSON.stringify(m.content)}
                  </div>
                </div>
              ))}
            </div>
            <SessionTimeline key={resumed.session_id} sessionId={resumed.session_id} onContinue={onContinue} />
            <button
              className="btn small"
              style={{ marginTop: 12 }}
              onClick={() => onContinue(resumed)}
            >
              继续对话
            </button>
          </>
        )}
      </Card>
    </div>
  )
}
