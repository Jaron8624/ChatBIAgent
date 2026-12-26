import { progressName, progressStatus, mergeTool, endProgress, type Step } from '../lib/childProgress'
import { useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowDownToLine, ArrowUp, ChartNoAxesCombined, Check, ChevronRight, Clipboard, Database, PanelRight, Square, ThumbsDown, ThumbsUp, Timer, X } from 'lucide-react'
import { api, getApiContext, streamChat, followTurn, type FollowCursor, type StreamEvent } from '../lib/api'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { ECharts } from 'echarts'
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
  interrupted?: boolean
  traceSpans?: TraceSpan[]
  progressNodes?: { node: string; status: 'start' | 'complete' | 'error'; outcome?: string; latencyMs?: number }[]
  chartOption?: Record<string, unknown>
}

interface SessionResumePayload {
  follow?: FollowCursor | null
  session_id: string
  messages: { role: string; content: string; interrupted?: boolean }[]
}

interface QueuedInput {
  id: string
  query: string
  knowledge_base_id?: string
}

const HELP_CARDS = [
  { title: '查订单量', quote: '查询 Olist 订单总数' },
  { title: '按州排名', quote: '查询 Olist 销售额最高的三个州' },
  { title: '看月度趋势', quote: '查询 Olist 2026 年上半年各月订单量，并画图' },
]

/** 实时节点进度条 */
function NodeProgress({ nodes }: { nodes: { node: string; status: 'start' | 'complete' | 'error'; outcome?: string; latencyMs?: number }[] }) {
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
    nl_compile: '语义 SQL 编译',
    reflection: '质量审核',
    direct: '直接回答',
  }
  return (
    <ol className="process-steps">
      {nodes.map((node, index) => (
        <li key={index} data-state={node.status}>
          <span className="step-state" aria-label={node.outcome || (node.status === 'error' ? '失败' : node.status === 'complete' ? '完成' : '进行中')}>
            {node.status === 'error' ? <X size={12} /> : node.status === 'complete' ? <Check size={12} /> : <span />}
          </span>
          <span>{nodeNames[node.node] || progressName(node.node)}{node.outcome && ` · ${node.outcome}`}</span>
          {node.latencyMs !== undefined && <span className="step-duration">{node.latencyMs.toFixed(0)} ms</span>}
        </li>
      ))}
    </ol>
  )
}

/** ECharts 图表渲染组件 */
function ChartView({ option }: { option: Record<string, unknown> }) {
  const chartRef = useRef<HTMLDivElement>(null)
  const chartInstance = useRef<ECharts | null>(null)
  const [chartError, setChartError] = useState(false)

  useEffect(() => {
    const observer = new ResizeObserver(() => {
      if (chartRef.current?.clientWidth) chartInstance.current?.resize()
    })
    let active = true
    void import('echarts').then((echarts) => {
      if (!active || !chartRef.current) return
      chartInstance.current ??= echarts.init(chartRef.current)
      chartInstance.current.setOption(option, true)
      observer.observe(chartRef.current)
      setChartError(false)
    }).catch(() => { if (active) setChartError(true) })
    return () => {
      active = false
      observer.disconnect()
    }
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
      aria-label="分析图表"
      style={{
        marginTop: 10,
        width: '100%',
        height: 320,
        border: '1px solid var(--border)',
        borderRadius: 6,
        background: '#fff',
      }}
    >{chartError && <p role="alert">图表暂时无法绘制，仍可查看回答中的数据。</p>}</div>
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

function MessageBubble({ msg, onFeedback, onInspect }: {
  msg: ChatMsg
  onFeedback?: (satisfied: boolean) => void
  onInspect: () => void
}) {
  const isUser = msg.role === 'user'
  const [copyStatus, setCopyStatus] = useState('')
  return (
    <article className={`chat-message ${isUser ? 'user-message' : 'agent-message'}`}>
      <div className="message-body">
        {/* 头部信息行 */}
        {!isUser && <div className="message-meta">
          <span className="message-mark"><ChartNoAxesCombined size={15} /></span>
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
              {(msg.latencyMs / 1000).toFixed(2)} 秒
            </span>
          )}
        </div>}

        {!isUser && !!msg.progressNodes?.length && (
          <details className="message-process" open={msg.streaming || undefined}>
            <summary><ChevronRight size={15} /><span>{msg.streaming ? '正在分析' : '执行过程'}</span><small>{msg.progressNodes.length} 步</small></summary>
            <NodeProgress nodes={msg.progressNodes} />
          </details>
        )}
        <div className="message-content" aria-busy={msg.streaming || undefined}>
          {isUser ? <p>{msg.content}</p> : <Markdown remarkPlugins={[remarkGfm]} disallowedElements={['img']}>{msg.chartOption ? msg.content.replace(/\x60{3}chart\s*[\s\S]*?(?:\x60{3}|$)/gi, '').trim() : msg.content}</Markdown>}
          {msg.streaming && !msg.content && <span role="status">正在处理问题…</span>}
          {msg.interrupted && <small role="status">这轮尚未完成，以上是已保存的回答片段。</small>}
        </div>

        {msg.reactMeta && <ReactTrace meta={msg.reactMeta} />}
        {msg.chartOption && <ChartView option={msg.chartOption} />}
        {!isUser && !msg.streaming && msg.content && (
          <div className="message-actions">
            <button type="button" title="复制回答" aria-label="复制回答" onClick={async () => {
              try { await navigator.clipboard.writeText(msg.content); setCopyStatus('已复制') }
              catch { setCopyStatus('复制失败') }
            }}>{copyStatus === '已复制' ? <Check size={15} /> : <Clipboard size={15} />}</button>
            <button type="button" title="有帮助" aria-label="有帮助" aria-pressed={msg.feedback === 'up'} onClick={() => onFeedback?.(true)}><ThumbsUp size={15} /></button>
            <button type="button" title="需改进" aria-label="需改进" aria-pressed={msg.feedback === 'down'} onClick={() => onFeedback?.(false)}><ThumbsDown size={15} /></button>
            {(msg.traceSpans?.length || msg.chartOption) && <button type="button" className="inspect-button" onClick={onInspect}><PanelRight size={15} />执行详情</button>}
            {copyStatus && <small role="status">{copyStatus}</small>}
          </div>
        )}
      </div>
    </article>
  )
}

export default function ChatView({
  initialSession,
  onInitialSessionLoaded,
  onTitleChange,
  onRunFinished,
}: {
  initialSession?: SessionResumePayload | null
  onInitialSessionLoaded?: () => void
  onTitleChange?: (title: string) => void
  onRunFinished?: () => void
} = {}) {
  const [messages, setMessages] = useState<ChatMsg[]>(() =>
    (initialSession?.messages || [])
      .filter((message) => message.role === 'user' || message.role === 'assistant')
      .map(({ role, content, interrupted }) => ({ role: role as ChatMsg['role'], content, interrupted })),
  )
  const [input, setInput] = useState('')
  const [pendingFollow, setPendingFollow] = useState(initialSession?.follow)
  const [busy, setBusy] = useState(false)
  const [pendingInputs, setPendingInputs] = useState<QueuedInput[]>([])
  const [wakeReady, setWakeReady] = useState<string | null>(null)
  const [wakePaused, setWakePaused] = useState(false)
  const [inboxError, setInboxError] = useState('')
  const [backgroundQueue, setBackgroundQueue] = useState(false)
  const [backgroundAvailable, setBackgroundAvailable] = useState(false)
  const [queuePolicySaving, setQueuePolicySaving] = useState(false)
  const [activeRun, setActiveRun] = useState<{ sessionId: string; runId: string } | null>(null)
  const [instructionStatus, setInstructionStatus] = useState('')
  const [instructionReceipt, setInstructionReceipt] = useState<{ sessionId: string; path: string } | null>(null)
  const instructionSubmission = useRef<{ id: string; run_id: string; query: string } | null>(null)
  const instructionSending = useRef(false)
  const [submittingInput, setSubmittingInput] = useState(false)
  const submissionRef = useRef<QueuedInput | null>(null)
  const queueSubmitting = useRef(false)
  const [sessionId, setSessionId] = useState(() =>
    initialSession?.session_id || localStorage.getItem('nexusmind.activeSessionId') || `web-${Date.now()}`,
  )
  const [kbList, setKbList] = useState<{ knowledge_bases: { knowledge_base_id: string }[] } | null>(null)
  const [kbId, setKbId] = useState('')
  const [inspected, setInspected] = useState<number | null>(null)
  const [inspectorTab, setInspectorTab] = useState<'trace' | 'chart'>('trace')
  const [modelUsed, setModelUsed] = useState('')
  const [awayFromBottom, setAwayFromBottom] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)
  const inspectorCloseRef = useRef<HTMLButtonElement>(null)
  const inspectorTriggerRef = useRef<HTMLElement | null>(null)
  const didRestore = useRef(false)
  const abortRef = useRef<AbortController | null>(null)
  const attemptedWake = useRef('')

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
    if (!awayFromBottom) bottomRef.current?.scrollIntoView({ block: 'end' })
  }, [messages, awayFromBottom])
  const title = messages.find((message) => message.role === 'user')?.content || ''
  useEffect(() => onTitleChange?.(title), [title, onTitleChange])
  useEffect(() => {
    if (inspected !== null) inspectorCloseRef.current?.focus()
  }, [inspected])
  const closeInspector = () => {
    setInspected(null)
    inspectorTriggerRef.current?.focus()
  }

  useEffect(() => {
    if (didRestore.current) return
    if (initialSession) {
      didRestore.current = true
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
        setPendingFollow(session.follow)
        setMessages(
          session.messages
            .filter((message) => message.role === 'user' || message.role === 'assistant')
            .map(({ role, content, interrupted }) => ({ role: role as ChatMsg['role'], content, interrupted })),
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

  const inboxPath = `/session/${encodeURIComponent(sessionId)}/inbox`
  const pauseKey = `nexusmind.inboxPaused.${sessionId}`
  const updateQueuePolicy = async (change: { paused?: boolean; background?: boolean }) => {
    setQueuePolicySaving(true)
    try {
      const result = await api.post<{ paused: boolean; background: boolean }>(`${inboxPath}/policy`, change)
      if (change.paused !== undefined) localStorage.removeItem(pauseKey)
      setWakePaused(result.paused || localStorage.getItem(pauseKey) === 'true')
      setBackgroundQueue(result.background)
      setInboxError('')
    } finally {
      setQueuePolicySaving(false)
    }
  }
  const pauseWake = async () => {
    if (!sessionId.startsWith('sess_')) return
    localStorage.setItem(pauseKey, 'true')
    setWakePaused(true)
    await updateQueuePolicy({ paused: true })
  }
  const showQueueError = (error: Error) => setInboxError(error.message)
  const readInbox = async (signal?: AbortSignal) => {
    const result = await api.get<{
      pending: QueuedInput[]; can_wake: boolean; paused: boolean; background: boolean; background_available: boolean
    }>(inboxPath, signal)
    if (signal?.aborted) return
    setBackgroundAvailable(result.background_available)
    setPendingInputs(result.pending)
    setWakeReady(result.can_wake ? sessionId : null)
    setWakePaused(result.paused || localStorage.getItem(pauseKey) === 'true')
    setBackgroundQueue(result.background)
    if (result.background && signal && !abortRef.current && !pendingFollow) {
      const snapshot = await api.post<SessionResumePayload>('/session/resume', { session_id: sessionId })
      if (signal.aborted || abortRef.current) return
      const visible = snapshot.messages
        .filter(message => message.role === 'user' || message.role === 'assistant')
        .map(({ role, content, interrupted }) => ({ role: role as ChatMsg['role'], content, interrupted }))
      setMessages(current => {
        const changed = visible.findIndex((message, index) =>
          current[index]?.role !== message.role || current[index]?.content !== message.content ||
          Boolean(current[index]?.interrupted) !== Boolean(message.interrupted))
        const keep = changed === -1 ? visible.length : changed
        return changed === -1 && visible.length === current.length
          ? current : [...current.slice(0, keep), ...visible.slice(keep)]
      })
    }
  }
  const refreshInbox = async () => {
    if (!sessionId.startsWith('sess_')) return
    await readInbox()
  }
  useEffect(() => {
    if (!sessionId.startsWith('sess_')) return
    const controller = new AbortController()
    const refresh = () => {
      if (document.visibilityState === 'visible') {
        void readInbox(controller.signal).catch(() => {
          if (!controller.signal.aborted) setWakeReady(null)
        })
      }
    }
    refresh()
    const timer = !busy ? window.setInterval(refresh, 3000) : null
    document.addEventListener('visibilitychange', refresh)
    return () => {
      controller.abort()
      if (timer !== null) window.clearInterval(timer)
      document.removeEventListener('visibilitychange', refresh)
    }
  }, [sessionId, inboxPath, busy])

  const stopKey = 'nexusmind.followStopped.' + sessionId
  const send = async (text?: string, item?: QueuedInput, automatic = false, follow?: FollowCursor) => {
    const query = (text ?? input).trim()
    if (!query && !follow) return
    if (!busy && abortRef.current) return
    if (!follow && (busy || (!item && pendingInputs.length > 0))) {
      if (!sessionId.startsWith('sess_') || queueSubmitting.current || item) return
      queueSubmitting.current = true
      setSubmittingInput(true)
      const previous = submissionRef.current
      const selection = kbId || undefined
      const entry = previous?.query === query && previous.knowledge_base_id === selection
        ? previous : { id: crypto.randomUUID(), query, knowledge_base_id: selection }
      submissionRef.current = entry
      try {
        await api.post(inboxPath, entry)
        setInboxError('')
        setInput(current => current.trim() === query ? '' : current)
        if (submissionRef.current?.id === entry.id) submissionRef.current = null
        await refreshInbox()
      } catch (e) {
        setInboxError((e as Error).message)
      } finally {
        queueSubmitting.current = false
        setSubmittingInput(false)
      }
      return
    }
    didRestore.current = true
    if (!item && !follow) setInput('')
    setWakeReady(null)
    setBusy(true)
    setAwayFromBottom(false)
    setActiveRun(follow ? { sessionId, runId: follow.run_id } : null)
    setInstructionStatus('')
    setInstructionReceipt(null)

    const history = messages.map((m) => ({ role: m.role, content: m.content }))
    if (!follow) setMessages((prev) => [...prev, { role: 'user', content: query }])

    const assistant: ChatMsg = { role: 'assistant', content: '', streaming: true, progressNodes: [] }
    setMessages(prev => [...(follow && prev.at(-1)?.interrupted ? prev.slice(0,-1) : prev), assistant])

    let answer = ''
    let intent = ''
    let confidence = 0
    let latency = 0
    let finished = false
    let reportedError = false
    let accepted = false
    let traceSpans: TraceSpan[] = []
    let flushTimer: ReturnType<typeof setTimeout> | null = null
    const progressNodes: Step[] = []
    const abortController = new AbortController()
    abortRef.current = abortController

    try {
      const receive = (evt: StreamEvent) => {
        if (evt.type === 'session' && evt.session_id && evt.durable) {
          accepted = true
          if (evt.run_id) setActiveRun({ sessionId: evt.session_id, runId: evt.run_id })
          setSessionId(evt.session_id)
          localStorage.setItem('nexusmind.activeSessionId', evt.session_id)
        }
        if (evt.type === 'intent') {
          intent = evt.intent || ''
          confidence = evt.confidence || 0
        }
        if (evt.type === 'node_start' || mergeTool(progressNodes, evt)) {
          if (evt.type === 'node_start') progressNodes.push({ node: evt.node || '', status: 'start' })
          setMessages((prev) => {
            const copy = [...prev]
            const last = copy[copy.length - 1]
            copy[copy.length - 1] = { ...last, progressNodes: [...progressNodes] }
            return copy
          })
        }
        if (evt.type === 'node_complete') {
          const child = /^child:([0-9]+):(?:data|schema|memory)_worker$/.exec(evt.node || '')
          if (child && evt.error) {
            for (const n of progressNodes) {
              if (n.node !== evt.node && n.node.startsWith(`child:${child[1]}:`) && n.status === 'start') {
                n.status = 'error'
                n.outcome = progressStatus(evt.node || '', evt.status)
              }
            }
          }
          const idx = progressNodes.findIndex((n) => n.node === evt.node && n.status === 'start')
          if (idx >= 0) {
            progressNodes[idx] = { node: evt.node || '', status: evt.error ? 'error' : 'complete', outcome: progressStatus(evt.node || '', evt.status), latencyMs: evt.latency_ms }
          } else {
            progressNodes.push({ node: evt.node || '', status: evt.error ? 'error' : 'complete', outcome: progressStatus(evt.node || '', evt.status), latencyMs: evt.latency_ms })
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
          if (['failed','timeout','interrupted'].includes(evt.status || '') && !reportedError) {
            reportedError = true
            answer += '\n❌ 本轮未成功完成，请查看执行状态或恢复。'
          }
          if (evt.model_used) setModelUsed(evt.model_used)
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
      }
      if (follow) await followTurn(sessionId, follow, receive, abortController.signal)
      else {
        const background = !item && backgroundQueue && !wakePaused && sessionId.startsWith('sess_')
        await streamChat({
          query, user_id: getApiContext().userId, session_id: sessionId,
          knowledge_base_id: kbId || undefined, queued_input_id: item?.id, messages: history,
          continue_read_only: background,
          // Each distinct user turn has its own client idempotency key; durable
          // queued turns retain the pre-existing queue input identifier.
          request_id: !item && !background && getApiContext().userId > 0 ? crypto.randomUUID() : undefined,
        }, receive, abortController.signal)
      }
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

    const aborted = abortController.signal.aborted
    if (automatic && accepted && !aborted && (!finished || reportedError)) {
      void pauseWake().catch(showQueueError)
    }
    setMessages((prev) => {
      if (automatic && !accepted && !aborted && (!finished || reportedError)) {
        return prev.slice(0, -2)
      }
      const copy = [...prev]
      copy[copy.length - 1] = {
        ...copy[copy.length - 1],
        content: answer,
        streaming: false,
        intent,
        confidence,
        latencyMs: latency,
        traceSpans,
        progressNodes: endProgress(progressNodes, aborted),
      }
      return copy
    })

    abortRef.current = null
    setWakeReady(null)
    setBusy(false)
    if ((finished && !reportedError) || abortController.signal.aborted) onRunFinished?.()
  }

  useEffect(() => {
    if (!pendingFollow || busy || abortRef.current) return
    // Defer until mount has settled, including React's development remount.
    const timer = window.setTimeout(() => {
      setPendingFollow(null)
      if (!abortRef.current && localStorage.getItem(stopKey) !== pendingFollow.run_id)
        void send('', undefined, false, pendingFollow)
    }, 0)
    return () => clearTimeout(timer)
  }, [pendingFollow, busy, stopKey])

  useEffect(() => {
    if (pendingFollow) return
    const head = pendingInputs[0]
    if (busy || abortRef.current || submittingInput || !didRestore.current || !head ||
        backgroundQueue || queuePolicySaving || wakeReady !== sessionId || wakePaused || localStorage.getItem(pauseKey) === 'true' ||
        document.visibilityState !== 'visible') return
    const key = `${sessionId}:${head.id}`
    if (attemptedWake.current === key) return
    attemptedWake.current = key
    void send(head.query, head, true)
  }, [busy, pendingInputs, wakeReady, wakePaused, sessionId, submittingInput, pauseKey, send, backgroundQueue, queuePolicySaving])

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

  const submitInstruction = async () => {
    const query = input.trim()
    if (!activeRun || activeRun.sessionId !== sessionId || !query || instructionSending.current) return
    if (query.length > 400) {
      setInstructionStatus('本轮指令最多 400 字。')
      return
    }
    instructionSending.current = true
    setSubmittingInput(true)
    const old = instructionSubmission.current
    const entry = old?.run_id === activeRun.runId && old.query === query
      ? old : { id: crypto.randomUUID(), run_id: activeRun.runId, query }
    instructionSubmission.current = entry
    try {
      const path = `/session/${encodeURIComponent(activeRun.sessionId)}/instructions`
      await api.post(path, entry)
      setInstructionReceipt({ sessionId: activeRun.sessionId, path: `${path}/${entry.run_id}/${entry.id}` })
      setInstructionStatus('指令已提交，等待本轮下一次工具决策。')
      setInput(current => current.trim() === query ? '' : current)
      instructionSubmission.current = null
    } catch (error) {
      setInstructionStatus((error as Error).message)
    } finally {
      instructionSending.current = false
      setSubmittingInput(false)
    }
  }

  useEffect(() => {
    if (!instructionReceipt || instructionReceipt.sessionId !== sessionId) return
    const controller = new AbortController()
    const check = async () => {
      const result = await api.get<{ status: 'pending' | 'assigned' | 'interrupted' | 'expired' }>(
        instructionReceipt.path, controller.signal,
      ).catch(() => null)
      if (!result || controller.signal.aborted) return
      if (result.status === 'assigned') {
        setInstructionStatus('指令已分配给本轮模型决策。')
      } else if (result.status === 'expired') {
        setInstructionStatus('本轮已结束，追加指令未进入模型。')
      } else if (result.status === 'interrupted') {
        setInstructionStatus('本轮已中断，恢复后可继续处理追加指令。')
      }
      if (result.status === 'assigned' || result.status === 'expired') setInstructionReceipt(null)
    }
    void check()
    const timer = window.setInterval(() => void check(), 1500)
    return () => {
      controller.abort()
      window.clearInterval(timer)
    }
  }, [instructionReceipt, sessionId])

  const composer = (
    <form className="chat-composer" onSubmit={(event) => { event.preventDefault(); void send() }}>
      {!!pendingInputs.length && <ol aria-label="下一轮队列">
        {pendingInputs.map((entry, index) => <li key={entry.id}>
          <span>{entry.query}</span>{' '}
          {index === 0 && !backgroundQueue && <button type="button"
            disabled={busy || queuePolicySaving || wakeReady !== sessionId} onClick={() => {
              attemptedWake.current = `${sessionId}:${entry.id}`
              void updateQueuePolicy({ paused: false }).then(() => send(entry.query, entry)).catch(showQueueError)
            }}>运行下一条</button>}{' '}
          <button type="button" onClick={() => void api.del(`${inboxPath}/${entry.id}`)
            .then(refreshInbox).catch((e: Error) => setInboxError(e.message))}>移除</button>
        </li>)}
      </ol>}
      {!!pendingInputs.length && wakePaused && <small role="status">自动运行已暂停。继续时请选择{backgroundQueue ? '恢复队列' : '运行下一条'}。</small>}
      {sessionId.startsWith('sess_') && backgroundAvailable && <div className="composer-actions">
        <button className="btn small" type="button" disabled={queuePolicySaving} onClick={() => {
          const paused = localStorage.getItem(pauseKey) === 'true' ? true : undefined
          void updateQueuePolicy({ background: !backgroundQueue, paused }).catch(showQueueError)
        }}>{backgroundQueue ? '关闭后台运行' : '启用后台运行（8 小时，只读）'}</button>
        {backgroundQueue && <small>{wakePaused ? '后台运行已暂停' : '新提问断线后继续执行，暂停会中止后台问答'}</small>}
        {backgroundQueue && <button className="btn small" type="button" disabled={queuePolicySaving}
          onClick={() => void updateQueuePolicy({ paused: !wakePaused }).catch(showQueueError)}>
          {wakePaused ? '恢复队列' : '暂停队列'}
        </button>}
      </div>}
      {inboxError && <small role="alert">{inboxError}</small>}
      {instructionStatus && <small role="status">{instructionStatus}</small>}
      {busy && activeRun?.sessionId === sessionId && activeRun && <button
        type="button" disabled={!input.trim() || submittingInput} onClick={() => void submitInstruction()}
      >追加到本轮</button>}
      <textarea aria-label="输入问题" placeholder="输入你的分析问题…" rows={2}
        value={input} onChange={(event) => setInput(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
            event.preventDefault()
            void send()
          }
        }} />
      <div className="composer-actions">
        <Database size={16} aria-hidden="true" />
        <select title="知识库" aria-label="知识库" value={kbId} onChange={(event) => setKbId(event.target.value)}>
          <option value="">使用业务域默认知识库</option>
          {[...new Set((kbList?.knowledge_bases ?? []).map((item) => item.knowledge_base_id))].map((id) =>
            <option key={id} value={id}>{id}</option>
          )}
        </select>
        <span className="composer-model">{modelUsed || '数据分析'}</span>
        {busy && sessionId.startsWith('sess_') && <button className="btn small" type="submit" disabled={!input.trim() || submittingInput}>加入下一轮</button>}
        {busy
          ? <button type="button" className="composer-send" title="停止" aria-label="停止" onClick={() => {
            if (activeRun?.sessionId === sessionId) localStorage.setItem(stopKey, activeRun.runId)
            const running = abortRef.current
            running?.abort()
            void pauseWake().catch(showQueueError)
          }}><Square size={15} fill="currentColor" /></button>
          : <button type="submit" className="composer-send" title={pendingInputs.length ? '加入下一轮' : '发送'}
              aria-label={pendingInputs.length ? '加入下一轮' : '发送'} disabled={!input.trim() || submittingInput}><ArrowUp size={19} /></button>}
      </div>
    </form>
  )

  if (!messages.length) return (
    <section className="chat-empty">
      <div className="chat-welcome">
        <div className="welcome-mark" aria-hidden="true"><ChartNoAxesCombined size={27} /></div>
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

  const selected = inspected === null ? null : messages[inspected]
  const downloadChart = () => {
    if (!selected?.chartOption) return
    const url = URL.createObjectURL(new Blob([JSON.stringify(selected.chartOption, null, 2)], { type: 'application/json' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'nexusmind-chart.json'
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  return (
    <div className={`chat-workspace ${selected ? 'inspector-open' : ''}`}>
    <section className="chat-thread">
      <div className="chat-scroll" onScroll={(event) => {
        const { scrollHeight, scrollTop, clientHeight } = event.currentTarget
        setAwayFromBottom(scrollHeight - scrollTop - clientHeight > 80)
      }}>
        <div className="chat-transcript" aria-label="对话记录">
          {messages.map((message, index) => (
            <MessageBubble key={index} msg={message} onFeedback={(satisfied) => void feedback(index, satisfied)}
              onInspect={() => {
                inspectorTriggerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
                setInspected(index)
                setInspectorTab(message.traceSpans?.length ? 'trace' : 'chart')
              }} />
          ))}
          <div ref={bottomRef} />
        </div>
      </div>
      <div className="chat-dock">
        {awayFromBottom && <button className="jump-latest" type="button" onClick={() => setAwayFromBottom(false)}><ArrowDown size={14} />回到最新</button>}
        {feedbackError && <p role="alert">{feedbackError}</p>}{composer}
      </div>
    </section>
    {selected && <aside className="run-inspector" aria-label="执行详情" onKeyDown={(event) => {
      if (event.key === 'Escape') closeInspector()
    }}>
      <header><PanelRight size={17} /><strong>执行详情</strong><button ref={inspectorCloseRef} type="button" className="icon-button" aria-label="关闭执行详情" onClick={closeInspector}><X size={18} /></button></header>
      <div className="inspector-tabs">
        {!!selected.traceSpans?.length && <button type="button" aria-pressed={inspectorTab === 'trace'} onClick={() => setInspectorTab('trace')}><Timer size={15} />耗时追踪</button>}
        {selected.chartOption && <button type="button" aria-pressed={inspectorTab === 'chart'} onClick={() => setInspectorTab('chart')}><ChartNoAxesCombined size={15} />图表</button>}
      </div>
      <div className="inspector-body">
        {inspectorTab === 'trace' && selected.traceSpans && <TraceView key={inspected} spans={selected.traceSpans} defaultOpen />}
        {inspectorTab === 'chart' && selected.chartOption && <><ChartView option={selected.chartOption} />
          <button className="btn chart-download" type="button" onClick={downloadChart}><ArrowDownToLine size={15} />下载图表配置</button></>}
      </div>
    </aside>}
    </div>
  )
}
