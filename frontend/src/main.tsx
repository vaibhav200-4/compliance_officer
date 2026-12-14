import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { Activity, ArrowUpRight, BookOpen, ChevronRight, CircleHelp, ClipboardList, LayoutDashboard, Menu, Plus, Search, Settings2, ShieldCheck, X } from 'lucide-react'
import '@fontsource-variable/inter'
import type { Assessment, Regulation, System } from './api'
import { Empty, useResource } from './common'
import { Dashboard } from './dashboard'
import { Analysis, Health, History, Library, Results, Settings, Wizard } from './pages'
import './styles.css'

const navigation = [
  { label: 'WORKSPACE', items: [
    { path: '/', label: 'Dashboard', icon: LayoutDashboard },
    { path: '/new', label: 'New assessment', icon: Plus },
    { path: '/history', label: 'Assessment history', icon: ClipboardList },
    { path: '/library', label: 'Regulatory library', icon: BookOpen },
  ] },
  { label: 'SYSTEM', items: [
    { path: '/health', label: 'System health', icon: Activity },
    { path: '/settings', label: 'Settings', icon: Settings2 },
  ] },
]

function App() {
  const location = useLocation()
  const navigate = useNavigate()
  const [sidebar, setSidebar] = useState(false)
  const [search, setSearch] = useState('')
  const searchInput = useRef<HTMLInputElement>(null)
  const [autoRefresh, setAutoRefresh] = useState(() => localStorage.getItem('compliance-auto-refresh') !== 'off')
  const [assessmentRevision, setAssessmentRevision] = useState(0)
  const healthInterval = Math.max(30000, Number(import.meta.env.VITE_SYSTEM_POLL_MS) || 60000)
  const assessments = useResource<{ assessments: Assessment[] }>('/assessments', 0, undefined, String(assessmentRevision))
  const system = useResource<System>('/system', autoRefresh ? healthInterval : 0)
  const regulations = useResource<{ regulations: Regulation[] }>('/regulations')
  const page = navigation.flatMap(group => group.items).find(item => item.path === location.pathname)?.label ||
    (location.pathname.startsWith('/analysis/') ? 'Live analysis' : 'Assessment results')
  const records = assessments.data?.assessments || []

  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        searchInput.current?.focus()
      }
      if (event.key === 'Escape') setSidebar(false)
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [])
  useEffect(() => {
    if (location.hash) requestAnimationFrame(() => document.getElementById(location.hash.slice(1))?.scrollIntoView())
    else window.scrollTo(0, 0)
  }, [location.pathname, location.hash])

  function searchAssessments(event: FormEvent) {
    event.preventDefault()
    const term = search.trim()
    navigate(term ? `/history?q=${encodeURIComponent(term)}` : '/history')
  }

  return <div className="app-shell">
    {sidebar && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setSidebar(false)} />}
    <aside className={`sidebar ${sidebar ? 'sidebar-open' : ''}`}>
      <Link to="/" className="brand" onClick={() => setSidebar(false)}><span className="brandmark"><ShieldCheck size={23} strokeWidth={2} /></span><span><strong>Compliance</strong><small>OFFICER AI</small></span></Link>
      <nav aria-label="Primary navigation">{navigation.map(group => <div className="nav-group" key={group.label}><p>{group.label}</p>{group.items.map(item => <NavLink end={item.path === '/'} key={item.path} to={item.path} onClick={() => setSidebar(false)}><item.icon size={17} /><span>{item.label}</span></NavLink>)}</div>)}</nav>
      <div className="sidebar-bottom"><Link to="/health" className="service-card"><span className="sidebar-pulse"><Activity size={17} /></span><span><strong>Backend status</strong><small>{system.error ? 'Unreachable' : system.data ? 'Connected' : 'Checking connection'}</small></span><ArrowUpRight size={14} /></Link></div>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <button className="icon-button menu-button" aria-label={sidebar ? 'Close navigation' : 'Open navigation'} onClick={() => setSidebar(value => !value)}>{sidebar ? <X size={21} /> : <Menu size={21} />}</button>
        <div className="breadcrumbs"><Link to="/">Workspace</Link><ChevronRight size={13} /><strong>{page}</strong></div>
        <form className="global-search" onSubmit={searchAssessments}><Search size={16} /><input ref={searchInput} aria-label="Search assessments" placeholder="Search assessments…" value={search} onChange={event => setSearch(event.target.value)} /><kbd>Ctrl K</kbd></form>
        <div className="topbar-actions"><Link className="icon-button" to="/library" aria-label="Open regulatory library"><CircleHelp size={20} /></Link><span className="topbar-divider" /><Link className="workspace-avatar" to="/settings" aria-label="Workspace settings"><ShieldCheck size={17} /></Link></div>
      </header>
      <main id="main-content"><Routes>
        <Route path="/" element={<Dashboard records={records} system={system.data} regulations={regulations.data?.regulations || []} loading={assessments.loading} error={assessments.error} systemError={system.error} />} />
        <Route path="/new" element={<Wizard regulations={regulations.data?.regulations || []} system={system.data} onSubmitted={() => setAssessmentRevision(value => value + 1)} />} />
        <Route path="/analysis/:id" element={<Analysis onFinished={setAssessmentRevision} />} />
        <Route path="/results/:id" element={<Results />} />
        <Route path="/history" element={<History records={records} loading={assessments.loading} error={assessments.error} />} />
        <Route path="/library" element={<Library regulations={regulations.data?.regulations || []} />} />
        <Route path="/health" element={<Health system={system.data} error={system.error} />} />
        <Route path="/settings" element={<Settings system={system.data} autoRefresh={autoRefresh} onRefresh={value => { setAutoRefresh(value); localStorage.setItem('compliance-auto-refresh', value ? 'on' : 'off') }} />} />
        <Route path="*" element={<div className="page"><Empty title="Page not found"><Link className="text-link" to="/">Return to the dashboard</Link></Empty></div>} />
      </Routes></main>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<BrowserRouter><App /></BrowserRouter>)
