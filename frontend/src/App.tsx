import { useEffect, useRef, useState } from 'react'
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

const CONSOLE_NAV: { id: ViewId; label: string; icon: string }[] = [
  { id: 'overview', label: '概览', icon: '◎' },
  { id: 'mcp', label: 'MCP 工具', icon: '⚙' },
  { id: 'eval', label: '评测中心', icon: '◈' },
  { id: 'monitor', label: '监控', icon: '◔' },
  { id: 'evolution', label: '自进化', icon: '↻' },
  { id: 'audit', label: '审计', icon: '◐' },
]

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
  const searchRef = useRef<HTMLInputElement>(null)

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
        searchRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const newChat = () => {
    setRestoreSession(null)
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
    setChatResetKey((k) => k + 1)
    setView('chat')
  }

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
      {label}
    </button>
  )

  return (
    <div className="app-shell">
      {sidebarOpen && <button type="button" className="sidebar-backdrop" aria-label="关闭导航" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="sidebar-logo">
          <div className="logo-mark" aria-hidden="true">N</div>
          <div><div className="title">NexusMind</div><div className="subtitle">数据分析工作台</div></div>
        </div>
        <nav className="sidebar-nav" aria-label="工作台导航">
          <button type="button" className="nav-item primary-nav" onClick={newChat}><span aria-hidden="true">＋</span> 新会话</button>
          <div className="nav-group-label">工作区</div>
          {navButton('chat', '当前对话')}
          {navButton('sessions', '会话')}
          {navButton('knowledge', '知识库')}
          {navButton('skills', 'Skills')}
          <div className="nav-group-label">管理与观测</div>
          {CONSOLE_NAV.map(({ id, label }) => navButton(id, label))}
        </nav>
        {/* 设置 */}
        <div className="sidebar-footer">
          <div
            className="nav-item"
            onClick={() => setSettingsOpen((o) => !o)}
            style={{ justifyContent: 'flex-start' }}
          >
            <span className="icon">⚙</span>
            <span>设置</span>
            <span style={{ marginLeft: 'auto', fontSize: 10, color: 'var(--text-2)' }}>
              {settingsOpen ? '▴' : '▾'}
            </span>
          </div>
          {settingsOpen && (
            <div style={{ padding: '8px 4px 2px' }}>
              <div className="role-switch">
                <span>身份</span>
                <select
                  value={role}
                  onChange={(e) => {
                    setRole(e.target.value)
                    setApiContext({ role: e.target.value })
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
          <button type="button" className="btn mobile-menu" aria-label="打开导航" aria-expanded={sidebarOpen} onClick={() => setSidebarOpen(!sidebarOpen)}>☰</button>
          <span className="view-title">{VIEW_TITLE[view]}</span>
          <div className="spacer" />
          <form className="session-search" role="search" onSubmit={(event) => { event.preventDefault(); goSearch() }}>
            <input ref={searchRef} aria-label="搜索会话" placeholder="搜索会话" value={globalSearch} onChange={(event) => setGlobalSearch(event.target.value)} />
            <kbd>Ctrl K</kbd>
          </form>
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
