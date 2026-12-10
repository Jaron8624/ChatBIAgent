import { useCallback, useEffect, useRef, useState } from 'react'
import { Activity, BookOpen, ChartNoAxesCombined, Database, FlaskConical, History, LayoutDashboard, Menu, MessageSquare, PanelLeftClose, PanelLeftOpen, Plug, Search, Settings2, ShieldCheck, Sparkles, SquarePen, Workflow } from 'lucide-react'
import { api, getApiContext, setApiContext } from './lib/api'
import ChatView from './views/ChatView'
import McpView from './views/McpView'
import KnowledgeView from './views/KnowledgeView'
import EvalView from './views/EvalView'
import MonitorView from './views/MonitorView'
import EvolutionView from './views/EvolutionView'
import SkillsView from './views/SkillsView'
import AuditView from './views/AuditView'
import OverviewView from './views/OverviewView'
import SessionsView from './views/SessionsView'

type DesktopEvent = { type: 'view'; view: 'chat' | 'sessions' } | { type: 'focus'; focused: boolean }
declare global {
  interface Window {
    chatBIDesktop?: { onEvent: (listener: (event: DesktopEvent) => void) => () => void }
  }
}

type ViewId =
  | 'chat'
  | 'overview'
  | 'sessions'
  | 'mcp'
  | 'knowledge'
  | 'eval'
  | 'monitor'
  | 'evolution'
  | 'skills'
  | 'audit'

const ICONS = { chat: MessageSquare, overview: LayoutDashboard, sessions: History, mcp: Plug,
  knowledge: Database, eval: FlaskConical, monitor: Activity, evolution: Workflow, skills: BookOpen, audit: ShieldCheck }

const VIEW_TITLE: Record<ViewId, string> = {
  chat: '对话',
  overview: '概览',
  sessions: '会话',
  mcp: 'MCP 工具',
  knowledge: '知识库',
  eval: '评测中心',
  monitor: '监控',
  evolution: '自进化',
  skills: 'Skills',
  audit: '审计',
}

const ROLES = ['admin', 'editor', 'viewer', 'guest']
type SessionPayload = { session_id: string; messages: { role: string; content: string }[]; summary?: string }
type Recent = { session_id: string; summary: string }

export default function App() {
  const [view, setView] = useState<ViewId>('chat')
  const [chatResetKey, setChatResetKey] = useState(0)
  const [restoreSession, setRestoreSession] = useState<{
    session_id: string
    messages: { role: string; content: string }[]
  } | null>(null)
  const [connected, setConnected] = useState<'ok' | 'bad' | 'pending'>('pending')
  const [role, setRole] = useState(getApiContext().role)
  const [userId, setUserId] = useState(getApiContext().userId)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [sessionFilter, setSessionFilter] = useState('')
  const [globalSearch, setGlobalSearch] = useState('')
  const [recent, setRecent] = useState<Recent[]>([])
  const [sessionStatus, setSessionStatus] = useState('')
  const [sessionPending, setSessionPending] = useState(false)
  const [chatTitle, setChatTitle] = useState('')
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('nexusmind.sidebarCollapsed') === 'true')
  const [sessionRevision, setSessionRevision] = useState(0)
  const searchRef = useRef<HTMLInputElement>(null)
  const openSequence = useRef(0)
  const refreshRecent = useCallback(() => {
    const controller = new AbortController()
    api.get<{ sessions: Recent[] }>('/session/list?limit=12', controller.signal)
      .then((response) => {
        if (controller.signal.aborted) return
        setRecent(response.sessions ?? [])
        setSessionStatus('')
      })
      .catch((error: Error) => {
        if (controller.signal.aborted) return
        setRecent([])
        setSessionStatus(/^(401|403):/.test(error.message) ? '登录后可查看历史会话' : '会话列表暂时不可用')
      })
    return () => controller.abort()
  }, [])
  useEffect(refreshRecent, [refreshRecent, role, userId, view, sessionRevision])
  useEffect(() => window.chatBIDesktop?.onEvent((event) => {
    if (event.type === 'view') setView(event.view)
    if (event.type === 'focus') document.documentElement.dataset.desktopFocused = String(event.focused)
  }), [])
  useEffect(() => {
    localStorage.setItem('nexusmind.sidebarCollapsed', String(collapsed))
  }, [collapsed])

  useEffect(() => {
    let alive = true
    const probe = async () => {
      try {
        await api.get<{ status: string }>('/health/ready')
        if (alive) setConnected('ok')
      } catch {
        if (alive) setConnected('bad')
      }
    }
    probe()
    const timer = setInterval(probe, 30_000)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [])

  // ⌘K 聚焦全局搜索
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCollapsed(false)
        setSidebarOpen(true)
        requestAnimationFrame(() => searchRef.current?.focus())
      }
      if (e.key === 'Escape') setSidebarOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const newChat = () => {
    openSequence.current += 1
    setSessionPending(false)
    setRestoreSession(null)
    setChatTitle('')
    localStorage.removeItem('nexusmind.activeSessionId')
    setChatResetKey((k) => k + 1)
    setView('chat')
    setSidebarOpen(false)
  }

  const continueSession = (session: {
    session_id: string
    messages: { role: string; content: string }[]
  }) => {
    setRestoreSession(session)
    setChatTitle(session.messages.find((item) => item.role === 'user')?.content || '')
    setChatResetKey((k) => k + 1)
    setView('chat')
    setSidebarOpen(false)
  }

  const openRecent = async (session: Recent) => {
    const sequence = ++openSequence.current
    setSessionPending(true)
    setSessionStatus('')
    try {
      const result = await api.post<SessionPayload>('/session/resume', { session_id: session.session_id })
      if (sequence !== openSequence.current) return
      continueSession(result)
    } catch {
      if (sequence === openSequence.current) setSessionStatus('无法打开该会话，请在会话列表中重试')
    } finally {
      if (sequence === openSequence.current) setSessionPending(false)
    }
  }

  const handleChatFinished = useCallback(() => setSessionRevision((value) => value + 1), [])

  const goSearch = () => {
    if (globalSearch.trim()) {
      setView('sessions')
      setSessionFilter(globalSearch.trim())
    }
  }

  const navigate = (next: ViewId) => {
    if (next === 'sessions') setSessionFilter('')
    setView(next)
    setSidebarOpen(false)
  }

  const navButton = (id: ViewId, label: string) => (
    <button type="button" key={id} className={`nav-item ${view === id ? 'active' : ''}`}
      aria-current={view === id ? 'page' : undefined} onClick={() => navigate(id)}>
      {(() => { const Icon = ICONS[id]; return <Icon size={16} aria-hidden="true" /> })()}<span>{label}</span>
    </button>
  )

  return (
    <div className={`app-shell workbench ${collapsed ? 'rail-only' : ''}`}>
      {sidebarOpen && <button type="button" className="sidebar-backdrop" aria-label="关闭导航" onClick={() => setSidebarOpen(false)} />}
      <div className="workspace-rail" aria-label="工作区快捷入口">
        <button className="workspace-emblem" type="button" aria-label="回到对话" onClick={() => navigate('chat')}><ChartNoAxesCombined size={21} /></button>
        {(['chat', 'knowledge', 'eval', 'monitor'] as const).map((id) => {
          const Icon = ICONS[id]
          return <button type="button" key={id} title={VIEW_TITLE[id]} aria-label={VIEW_TITLE[id]} aria-current={view === id ? 'page' : undefined} onClick={() => navigate(id)}><Icon size={19} /></button>
        })}
        <button type="button" className="rail-toggle" aria-label={collapsed ? '展开侧栏' : '折叠侧栏'} onClick={() => setCollapsed(!collapsed)}>
          {collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}
        </button>
      </div>
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="sidebar-logo">
          <div><div className="title">NexusMind</div><div className="subtitle">数据分析工作区</div></div>
        </div>
        <nav className="sidebar-nav" aria-label="工作台导航">
          <button type="button" className="nav-item primary-nav" onClick={newChat}><SquarePen size={16} /> 新会话</button>
          <form className="session-search" role="search" onSubmit={(event) => { event.preventDefault(); goSearch(); setSidebarOpen(false) }}>
            <Search size={15} aria-hidden="true" />
            <input ref={searchRef} aria-label="搜索会话" placeholder="搜索会话" value={globalSearch} onChange={(event) => setGlobalSearch(event.target.value)} />
            <kbd>Ctrl K</kbd>
          </form>
          <div className="nav-group-label">工作区</div>
          {navButton('chat', '当前对话')}
          {navButton('sessions', '会话')}
          {navButton('knowledge', '知识库')}
          {navButton('skills', 'Skills')}
          <div className="nav-group-label">最近会话</div>
          {sessionStatus && <p className="sidebar-note" role="status">{sessionStatus}</p>}
          {recent.length === 0 && !sessionStatus && <p className="sidebar-note">暂无已保存的会话</p>}
          {recent.filter((item) => !globalSearch.trim() || item.summary?.toLowerCase().includes(globalSearch.trim().toLowerCase())).map((item) =>
            <button type="button" className="nav-item recent-session" key={item.session_id} disabled={sessionPending} onClick={() => void openRecent(item)}>
              <MessageSquare size={14} /><span>{item.summary || '未命名会话'}</span>
            </button>)}
          <div className="nav-group-label">管理与观测</div>
          {(['overview', 'mcp', 'eval', 'monitor', 'evolution', 'audit'] as const).map((id) => navButton(id, VIEW_TITLE[id]))}
        </nav>
        {/* 设置 */}
        <div className="sidebar-footer">
          <button type="button"
            className="nav-item"
            onClick={() => setSettingsOpen((o) => !o)}
            aria-expanded={settingsOpen}
          >
            <Settings2 size={16} />
            <span>设置</span>
            <span style={{ marginLeft: 'auto', fontSize: 10, color: 'var(--text-2)' }}>
              {settingsOpen ? '▴' : '▾'}
            </span>
          </button>
          {settingsOpen && (
            <div style={{ padding: '8px 4px 2px' }}>
              <div className="role-switch">
                <span>身份</span>
                <select
                  value={role}
                  onChange={(e) => {
                    setRole(e.target.value)
                    setApiContext({ role: e.target.value })
                    setRecent([])
                    newChat()
                  }}
                >
                  {ROLES.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </div>
              <div className="role-switch" style={{ marginTop: 8 }}>
                <span>UID</span>
                <input
                  className="input"
                  style={{ flex: 1, padding: '5px 8px', fontSize: 12 }}
                  type="number"
                  min={0}
                  value={userId}
                  onChange={(e) => {
                    const v = Number(e.target.value) || 0
                    setUserId(v)
                    setApiContext({ userId: v })
                    setRecent([])
                    newChat()
                  }}
                />
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* ======== 主区域 ======== */}
      <main className="main-area">
        <header className="topbar">
          <button type="button" className="btn mobile-menu" aria-label="打开导航" aria-expanded={sidebarOpen} onClick={() => setSidebarOpen(!sidebarOpen)}><Menu size={19} /></button>
          <span className="view-title"><Sparkles size={16} aria-hidden="true" />{view === 'chat' ? chatTitle || '数据助手' : VIEW_TITLE[view]}</span>
          <div className="spacer" />
          <div className="conn-dot" role="status"><span className={`dot ${connected}`} />
            {connected === 'ok' ? '服务在线' : connected === 'bad' ? '服务不可用' : '连接中'}
          </div>
        </header>
        <div className="view-container" style={view === 'chat' ? { padding: 0, display: 'flex', flexDirection: 'column' } : undefined}>
          <div hidden={view !== 'chat'} className="chat-mount">
            <ChatView
              key={chatResetKey}
              initialSession={restoreSession}
              onInitialSessionLoaded={() => setRestoreSession(null)}
              onTitleChange={setChatTitle}
              onRunFinished={handleChatFinished}
            />
          </div>
          {view === 'overview' && <OverviewView onNavigate={(v) => setView(v as ViewId)} />}
          {view === 'sessions' && <SessionsView onContinue={continueSession} filter={sessionFilter} />}
          {view === 'mcp' && <McpView />}
          {view === 'knowledge' && <KnowledgeView />}
          {view === 'eval' && <EvalView />}
          {view === 'monitor' && <MonitorView />}
          {view === 'evolution' && <EvolutionView />}
          {view === 'skills' && <SkillsView />}
          {view === 'audit' && <AuditView />}
        </div>
      </main>
    </div>
  )
}
