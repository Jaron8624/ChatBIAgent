import { useEffect, useRef, useState } from 'react'
import { api, getApiContext, streamChat, type StreamEvent } from '../lib/api'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import * as echarts from 'echarts'
import { TraceTimeline as TraceView } from '../components/TraceTimeline'
import type { TraceSpan } from '../lib/traceTimeline'

interface ToolCall {
  tool: string
  args: Record<string, unknown>
}

interface ReactMeta {
  iterations: number
  tool_calls?: ToolCall[]
  forced_final?: boolean
  trace?: { round: number; thought?: string; action?: string; observation?: string }[]
}

interface ChatMsg {
  role: 'user' | 'assistant'
  content: string
  intent?: string
  confidence?: number
  requiresHuman?: boolean
  latencyMs?: number
  reactMeta?: ReactMeta
  mcpResults?: string[]
  ragResult?: string
  feedback?: 'up' | 'down'
  streaming?: boolean
  traceSpans?: TraceSpan[]
  progressNodes?: { node: string; status: 'start' | 'complete' | 'error'; latencyMs?: number }[]
  chartOption?: Record<string, unknown>
}

interface SessionResumePayload {
  session_id: string
  messages: { role: string; content: string }[]
}

const HELP_CARDS = [
  { title: '查订单量', quote: '查询 Olist 订单总数' },
  { title: '按州排名', quote: '查询 Olist 销售额最高的三个州' },
  { title: '看月度趋势', quote: '查询 Olist 2026 年上半年各月订单量，并画图' },
]

/** 实时节点进度条 */
function NodeProgress({ nodes }: { nodes: { node: string; status: 'start' | 'complete' | 'error'; latencyMs?: number }[] }) {
  if (!nodes.length) return null
  const nodeNames: Record<string, string> = {
    supervisor: '意图识别',
    retrieve_all: '并行检索',
    rag_agent: '知识检索',
    memory_agent: '记忆检索',
    mcp_tools: '工具调用',
    react_loop: 'ReAct 迭代',
    coordinate: '协调执行',
    plan: '任务规划',
    explore: '探索检索',
    synthesize: '汇总生成',
    reflection: '质量审核',
    direct: '直接回答',
  }
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 8 }}>
      {nodes.map((n, i) => {
        const dotColor = n.status === 'error' ? '#dc2626' : n.status === 'complete' ? '#16a34a' : '#8a8a8a'
        return (
          <div
            key={i}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 5,
              padding: '2px 10px',
              borderRadius: 12,
              fontSize: 11,
              background: '#f0f1f3',
              color: '#4a4a4a',
              border: '1px solid #e2e4e8',
            }}
          >
            <span style={{
              width: 6,
              height: 6,
              borderRadius: '50%',
              background: dotColor,
              display: 'inline-block',
              flexShrink: 0,
            }} />
            <span>{nodeNames[n.node] || n.node}</span>
            {n.latencyMs !== undefined && (
              <span style={{ color: '#8a8a8a', fontSize: 10 }}>{n.latencyMs.toFixed(0)}ms</span>
            )}
          </div>
        )
      })}
    </div>
  )
}

/** ECharts 图表渲染组件 */
function ChartView({ option }: { option: Record<string, unknown> }) {
  const chartRef = useRef<HTMLDivElement>(null)
  const chartInstance = useRef<echarts.ECharts | null>(null)

  useEffect(() => {
    if (!chartRef.current) return
    if (!chartInstance.current) {
      chartInstance.current = echarts.init(chartRef.current)
    }
    chartInstance.current.setOption(option, true)

    const observer = new ResizeObserver(() => {
      if (chartRef.current?.clientWidth) chartInstance.current?.resize()
    })
    observer.observe(chartRef.current)
    return () => observer.disconnect()
  }, [option])

  useEffect(() => {
    return () => {
      chartInstance.current?.dispose()
      chartInstance.current = null
    }
  }, [])

  return (
    <div
      ref={chartRef}
      style={{
        marginTop: 10,
        width: '100%',
        height: 320,
        border: '1px solid var(--border)',
        borderRadius: 6,
        background: '#fff',
      }}
    />
  )
}

/** ReAct 执行轨迹折叠面板 */
function ReactTrace({ meta }: { meta: ReactMeta }) {
  const [open, setOpen] = useState(false)
  const [openStep, setOpenStep] = useState<number | null>(null)
  return (
    <div
      style={{
        marginTop: 10,
        border: '1px solid var(--border)',
        background: '#f7f8fa',
        borderRadius: 6,
        padding: '8px 12px',
      }}
    >
      <div
        style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}
        onClick={() => setOpen(!open)}
      >
        <span style={{ color: 'var(--text-1)', fontSize: 12, fontWeight: 500 }}>▶ ReAct 轨迹</span>
        <span style={{ fontSize: 11, color: 'var(--text-2)', background: '#fff', padding: '1px 6px', borderRadius: 4, border: '1px solid var(--border)' }}>
          {meta.iterations} 轮迭代
        </span>
        {meta.tool_calls && (
          <span style={{ fontSize: 11, color: 'var(--text-2)', background: '#fff', padding: '1px 6px', borderRadius: 4, border: '1px solid var(--border)' }}>
            {meta.tool_calls.length} 次工具调用
          </span>
        )}
        {meta.forced_final && (
          <span style={{ fontSize: 11, color: '#ca8a04', background: '#fff', padding: '1px 6px', borderRadius: 4, border: '1px solid rgba(202,138,4,0.3)' }}>
            强制摘要兜底
          </span>
        )}
        <span style={{ marginLeft: 'auto', color: 'var(--text-2)', fontSize: 11 }}>
          {open ? '收起 ▴' : '展开 ▾'}
        </span>
      </div>
      {open && (
        <div style={{ marginTop: 10 }}>
          {meta.tool_calls?.map((c, i) => (
            <div
              key={i}
              style={{
                fontFamily: 'var(--mono)',
                fontSize: 11.5,
                color: 'var(--text-1)',
                padding: '4px 0',
                borderBottom: '1px dashed var(--border)',
              }}
            >
              <span style={{ color: 'var(--green)' }}>✓</span>{' '}
              <span style={{ color: 'var(--accent)' }}>{c.tool}</span>(
              {JSON.stringify(c.args)})
            </div>
          ))}
          {meta.trace?.map((t, i) => (
            <div key={i} style={{ marginTop: 6 }}>
              <div
                style={{ cursor: 'pointer', fontSize: 11.5, color: 'var(--text-2)' }}
                onClick={() => setOpenStep(openStep === i ? null : i)}
              >
                Round {t.round} · {t.action || ''} {openStep === i ? '▴' : '▾'}
              </div>
              {openStep === i && (
                <div style={{ paddingLeft: 12, marginTop: 4 }}>
                  {t.thought && (
                    <div style={{ fontSize: 11.5, color: 'var(--text-2)', marginBottom: 4 }}>
                      💭 {t.thought}
                    </div>
                  )}
                  {t.observation && (
                    <pre className="code-block" style={{ maxHeight: 160, overflow: 'auto' }}>
                      {t.observation}
                    </pre>
                  )}
                </div>
              )}
            </div>
          ))}
          {!meta.trace && !meta.tool_calls?.length && (
            <div style={{ fontSize: 11.5, color: 'var(--text-2)' }}>无详细轨迹数据</div>
          )}
        </div>
      )}
    </div>
  )
}

function MessageBubble({ msg, onFeedback }: { msg: ChatMsg; onFeedback?: (satisfied: boolean) => void }) {
  const isUser = msg.role === 'user'
  return (
    <article className={`chat-message ${isUser ? 'user-message' : 'agent-message'}`}>
      {/* 头像 — 纯色无渐变 */}
      <div
        style={{
          width: 28,
          height: 28,
          borderRadius: 6,
          flexShrink: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          fontSize: 12,
          fontWeight: 700,
          color: '#fff',
          background: isUser ? '#8a8a8a' : 'var(--accent)',
        }}
      >
        {isUser ? '你' : 'N'}
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        {/* 头部信息行 */}
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 6 }}>
          <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-0)' }}>
            {isUser ? '用户' : 'NexusMind Agent'}
          </span>
          {msg.intent && (
            <span style={{ fontSize: 11, color: 'var(--text-2)', background: 'var(--bg-2)', padding: '1px 6px', borderRadius: 4 }}>
              {msg.intent}
            </span>
          )}
          {msg.requiresHuman && (
            <span style={{ fontSize: 11, color: 'var(--red)', background: 'rgba(220,38,38,0.06)', padding: '1px 6px', borderRadius: 4 }}>
              已升级人工
            </span>
          )}
          {msg.latencyMs !== undefined && (
            <span style={{ fontSize: 11, color: 'var(--text-2)', marginLeft: 'auto' }}>
              {msg.latencyMs.toFixed(0)} ms
            </span>
          )}
        </div>

        <div className="message-content" aria-busy={msg.streaming || undefined}>
          {isUser ? <p>{msg.content}</p> : <Markdown remarkPlugins={[remarkGfm]} disallowedElements={['img']}>{msg.chartOption ? msg.content.replace(/\x60{3}chart\s*[\s\S]*?(?:\x60{3}|$)/gi, '').trim() : msg.content}</Markdown>}
          {msg.streaming && !msg.content && <span role="status">正在处理问题…</span>}
        </div>

        {msg.reactMeta && <ReactTrace meta={msg.reactMeta} />}
        {msg.chartOption && <ChartView option={msg.chartOption} />}
        {msg.traceSpans && <TraceView spans={msg.traceSpans} />}
        {msg.progressNodes && msg.progressNodes.length > 0 && <NodeProgress nodes={msg.progressNodes} />}

        {/* 反馈 — 更简洁 */}
        {!isUser && !msg.streaming && msg.content && (
          <div style={{ display: 'flex', gap: 6, marginTop: 8, alignItems: 'center' }}>
            <button
              className="btn small"
              style={{
                padding: '2px 8px',
                fontSize: 11,
                opacity: msg.feedback ? 1 : 0.5,
                ...(msg.feedback === 'up' ? { borderColor: 'var(--green)', color: 'var(--green)' } : {}),
              }}
              onClick={() => onFeedback?.(true)}
            >
              👍
            </button>
            <button
              className="btn small"
              style={{
                padding: '2px 8px',
                fontSize: 11,
                opacity: msg.feedback ? 1 : 0.5,
                ...(msg.feedback === 'down' ? { borderColor: 'var(--red)', color: 'var(--red)' } : {}),
              }}
              onClick={() => onFeedback?.(false)}
            >
              👎
            </button>
            {msg.feedback && (
              <span style={{ fontSize: 11, color: 'var(--text-2)' }}>已反馈</span>
            )}
          </div>
        )}
      </div>
    </article>
  )
}

export default function ChatView({
  initialSession,
  onInitialSessionLoaded,
}: {
  initialSession?: SessionResumePayload | null
  onInitialSessionLoaded?: () => void
} = {}) {
  const [messages, setMessages] = useState<ChatMsg[]>(() =>
    (initialSession?.messages || [])
      .filter((message) => message.role === 'user' || message.role === 'assistant')
      .map((message) => ({ role: message.role as ChatMsg['role'], content: message.content })),
  )
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [sessionId, setSessionId] = useState(() =>
    initialSession?.session_id || localStorage.getItem('nexusmind.activeSessionId') || `web-${Date.now()}`,
  )
  const [kbList, setKbList] = useState<{ knowledge_bases: { knowledge_base_id: string }[] } | null>(null)
  const [kbId, setKbId] = useState('')
  const bottomRef = useRef<HTMLDivElement>(null)
  const didRestore = useRef(false)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    api
      .get<{ knowledge_bases: { knowledge_base_id: string }[] }>(
        `/knowledge-bases?user_id=${getApiContext().userId}`,
      )
      .then((r) => {
        setKbList(r)
      })
      .catch(() => {})
  }, [])

  useEffect(() => () => abortRef.current?.abort(), [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    if (didRestore.current) return
    if (initialSession) {
      didRestore.current = true
      setSessionId(initialSession.session_id)
      setMessages(
        initialSession.messages
          .filter((message) => message.role === 'user' || message.role === 'assistant')
          .map((message) => ({ role: message.role as ChatMsg['role'], content: message.content })),
      )
      localStorage.setItem('nexusmind.activeSessionId', initialSession.session_id)
      onInitialSessionLoaded?.()
      return
    }
    if (busy || !localStorage.getItem('nexusmind.activeSessionId')) return
    let current = true
    api
      .post<SessionResumePayload>('/session/resume', { session_id: sessionId })
      .then((session) => {
        if (!current) return
        didRestore.current = true
        setMessages(
          session.messages
            .filter((message) => message.role === 'user' || message.role === 'assistant')
            .map((message) => ({ role: message.role as ChatMsg['role'], content: message.content })),
        )
      })
      .catch(() => {
        if (!current) return
        localStorage.removeItem('nexusmind.activeSessionId')
        setSessionId(`web-${Date.now()}`)
        setMessages([])
      })
    return () => {
      current = false
    }
  }, [initialSession, onInitialSessionLoaded, busy, sessionId])

  const send = async (text?: string) => {
    const query = (text ?? input).trim()
    if (!query || busy) return
    didRestore.current = true
    setInput('')
    setBusy(true)

    const history = messages.map((m) => ({ role: m.role, content: m.content }))
    setMessages((prev) => [...prev, { role: 'user', content: query }])

    const assistant: ChatMsg = { role: 'assistant', content: '', streaming: true, progressNodes: [] }
    setMessages((prev) => [...prev, assistant])

    let answer = ''
    let intent = ''
    let confidence = 0
    let latency = 0
    let finished = false
    let reportedError = false
    let traceSpans: TraceSpan[] = []
    let flushTimer: ReturnType<typeof setTimeout> | null = null
    const progressNodes: ChatMsg['progressNodes'] = []
    const abortController = new AbortController()
    abortRef.current = abortController

    try {
      await streamChat(
        {
          query,
          user_id: getApiContext().userId,
          session_id: sessionId,
          knowledge_base_id: kbId || undefined,
          messages: history,
        },
        (evt: StreamEvent) => {
          if (evt.type === 'intent') {
            intent = evt.intent || ''
            confidence = evt.confidence || 0
          }
          if (evt.type === 'node_start') {
            progressNodes.push({ node: evt.node || '', status: 'start' })
            setMessages((prev) => {
              const copy = [...prev]
              const last = copy[copy.length - 1]
              copy[copy.length - 1] = { ...last, progressNodes: [...progressNodes] }
              return copy
            })
          }
          if (evt.type === 'node_complete') {
            const idx = progressNodes.findIndex((n) => n.node === evt.node && n.status === 'start')
            if (idx >= 0) {
              progressNodes[idx] = { node: evt.node || '', status: evt.error ? 'error' : 'complete', latencyMs: evt.latency_ms }
            } else {
              progressNodes.push({ node: evt.node || '', status: evt.error ? 'error' : 'complete', latencyMs: evt.latency_ms })
            }
            setMessages((prev) => {
              const copy = [...prev]
              const last = copy[copy.length - 1]
              copy[copy.length - 1] = { ...last, progressNodes: [...progressNodes] }
              return copy
            })
          }
          if (evt.type === 'answer') {
            answer += evt.content || ''
            // throttle: 每 30ms 批量刷新一次，避免 React batching 导致文字"突然出现"
            if (!flushTimer) {
              flushTimer = window.setTimeout(() => {
                setMessages((prev) => {
                  const copy = [...prev]
                  copy[copy.length - 1] = { ...copy[copy.length - 1], content: answer }
                  return copy
                })
                flushTimer = null
              }, 30)
            }
          }
          if (evt.type === 'chart' && evt.option) {
            setMessages((prev) => {
              const copy = [...prev]
              copy[copy.length - 1] = { ...copy[copy.length - 1], chartOption: evt.option }
              return copy
            })
          }
          if (evt.type === 'trace' && evt.spans) {
            traceSpans = (evt.spans as unknown) as TraceSpan[]
          }

          if (evt.type === 'finished') {
            finished = true
            latency = evt.latency_ms || 0
            if (evt.session_id && !reportedError) {
              setSessionId(evt.session_id)
              localStorage.setItem('nexusmind.activeSessionId', evt.session_id)
            }
          }
          if (evt.type === 'error') {
            reportedError = true
            answer += `\n❌ ${evt.content || '未知错误'}`
          }
        },
        abortController.signal,
      )
      if (!finished && !reportedError) throw new Error('连接提前断开，请重试。')
    } catch (e) {
      if ((e as Error).name === 'AbortError') {
        answer = answer ? answer + '\n\n已停止接收。' : '已停止接收。'
      } else {
        answer += `\n\n请求失败：${(e as Error).message}`
      }
    }

    // 清理 flushTimer 避免泄漏
    if (flushTimer) {
      clearTimeout(flushTimer)
      flushTimer = null
    }

    setMessages((prev) => {
      const copy = [...prev]
      copy[copy.length - 1] = {
        ...copy[copy.length - 1],
        content: answer,
        streaming: false,
        intent,
        confidence,
        latencyMs: latency,
        traceSpans,
        progressNodes: [...progressNodes],
      }
      return copy
    })

    abortRef.current = null
    setBusy(false)
  }

  const [feedbackError, setFeedbackError] = useState('')
  const feedback = async (idx: number, satisfied: boolean) => {
    setFeedbackError('')
    try {
      await api.post('/monitor/feedback', { session_id: sessionId, satisfied })
      setMessages((previous) => previous.map((message, index) =>
        index === idx ? { ...message, feedback: satisfied ? 'up' : 'down' } : message))
    } catch {
      setFeedbackError('反馈提交失败，请稍后重试。')
    }
  }

  const composer = (
    <form className="chat-composer" onSubmit={(event) => { event.preventDefault(); void send() }}>
      <textarea aria-label="输入问题" placeholder="输入一个业务问题…" rows={2}
        value={input} onChange={(event) => setInput(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
            event.preventDefault()
            void send()
          }
        }} />
      <div className="composer-actions">
        <select title="知识库" aria-label="知识库" value={kbId} onChange={(event) => setKbId(event.target.value)}>
          <option value="">使用业务域默认知识库</option>
          {[...new Set((kbList?.knowledge_bases ?? []).map((item) => item.knowledge_base_id))].map((id) =>
            <option key={id} value={id}>{id}</option>
          )}
        </select>
        {busy
          ? <button type="button" className="composer-send" onClick={() => abortRef.current?.abort()}>停止</button>
          : <button type="submit" className="composer-send" disabled={!input.trim()}>发送 <span aria-hidden="true">↑</span></button>}
      </div>
    </form>
  )

  if (!messages.length) return (
    <section className="chat-empty">
      <div className="chat-welcome">
        <div className="welcome-mark" aria-hidden="true">N</div>
        <h1>你想了解哪些数据？</h1>
        <p>查询业务数据、分析趋势，或结合知识库核对业务规定。</p>
        {composer}
        <div className="chat-starters" aria-label="示例问题">
          {HELP_CARDS.map((card) => <button key={card.title} type="button" onClick={() => setInput(card.quote)}>
            <strong>{card.title}</strong><span>{card.quote}</span>
          </button>)}
        </div>
      </div>
    </section>
  )

  return (
    <section className="chat-thread">
      <div className="chat-scroll">
        <div className="chat-transcript" aria-label="对话记录">
          {messages.map((message, index) => (
            <MessageBubble key={index} msg={message} onFeedback={(satisfied) => void feedback(index, satisfied)} />
          ))}
          <div ref={bottomRef} />
        </div>
      </div>
      <div className="chat-dock">{feedbackError && <p role="alert">{feedbackError}</p>}{composer}</div>
    </section>
  )
}
