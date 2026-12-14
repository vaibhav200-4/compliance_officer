import { useState } from 'react'
import { Activity, ArrowDownRight, ArrowRight, ArrowUpRight, Check, ClipboardCheck, FileText, Gauge, Layers3, Plus, ShieldCheck } from 'lucide-react'
import { Area, AreaChart, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis } from 'recharts'
import { Link } from 'react-router-dom'
import type { Assessment, Provider, Regulation, System } from './api'
import { active } from './api'
import { Badge, Empty, ErrorNotice, formatDate, FrameworkCards, Loading } from './common'
import { Button } from './components/ui/button'
import { Card } from './components/ui/card'

const providerNames: Record<string, string> = { groq: 'Groq', gemini: 'Google Gemini', nvidia: 'NVIDIA' }
const assessmentLink = (row: Assessment) =>
  `/${active(row.status) || row.status === 'FAILED' ? 'analysis' : 'results'}/${row.job_id}`

export function ProviderList({ providers }: { providers: Provider[] }) {
  return <div className="provider-list">{providers.map(provider => {
    const state = !provider.configured ? 'Unconfigured' : !provider.selected ? 'Disabled' : !provider.metrics?.requests ? 'Configured' : provider.metrics.failures ? 'Failures observed' : 'Responses observed'
    return <div className="provider" key={provider.id}>
      <span className={`provider-icon ${provider.id}`}>{provider.id === 'groq' ? 'G' : provider.id === 'gemini' ? '✦' : 'N'}</span>
      <div><strong>{providerNames[provider.id]}</strong><small>{provider.model || 'No model configured'}</small></div>
      <span className={`provider-state ${provider.metrics?.failures ? 'provider-warning' : !provider.metrics?.requests ? 'provider-idle' : ''}`}><i />{state}</span>
    </div>
  })}</div>
}

export function AssessmentTable({ rows, tools }: { rows: Assessment[]; tools?: (row: Assessment) => React.ReactNode }) {
  if (!rows.length) return <Empty title="No assessments to show">Start an assessment to see its results here.</Empty>
  return <div className="table-wrap"><table><thead><tr><th>Assessment</th><th>Status</th><th>Score</th>{tools && <th>Reports</th>}<th aria-label="Open" /></tr></thead>
    <tbody>{rows.map(row => <tr key={row.job_id}>
      <td><div className="table-title"><span className="doc-icon"><FileText size={15} /></span><div><Link to={assessmentLink(row)}>{row.policy_name || 'Policy assessment'}</Link><small>{row.company_name || 'GDPR'} · {formatDate(row.timestamp)}</small></div></div></td>
      <td><Badge status={row.status} /></td><td className="score">{row.overall_score == null ? '—' : `${row.overall_score.toFixed(1)}%${row.score_provisional ? " (provisional)" : ""}`}</td>
      {tools && <td>{tools(row)}</td>}<td><Link className="row-arrow" aria-label="Open assessment" to={assessmentLink(row)}><ArrowUpRight size={16} /></Link></td>
    </tr>)}</tbody></table></div>
}

function ComplianceChart({ records }: { records: Assessment[] }) {
  const [view, setView] = useState<'outcomes' | 'trend'>('outcomes')
  const scores = records.filter(row => row.overall_score != null).slice(0, 10).reverse()
  const counts = [
    { name: 'Completed', color: '#7362E5', value: records.filter(r => r.status === 'COMPLETED').length },
    { name: 'Needs attention', color: '#F6B96F', value: records.filter(r => !active(r.status) && r.status !== 'COMPLETED').length },
    { name: 'In progress', color: '#BFB2F8', value: records.filter(r => active(r.status)).length },
  ]
  return <Card className="rail-card chart-card">
    <header className="panel-heading"><div><h2>Compliance overview</h2><p>Across your assessments</p></div><span className="icon-tile violet tiny"><Activity size={15} /></span></header>
    <div className="segmented" aria-label="Chart view"><button aria-pressed={view === 'outcomes'} onClick={() => setView('outcomes')}>Outcomes</button><button aria-pressed={view === 'trend'} onClick={() => setView('trend')}>Score trend</button></div>
    {view === 'outcomes' && <><div className="donut">
      {records.length ? <ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={counts} dataKey="value" nameKey="name" innerRadius="65%" outerRadius="88%" paddingAngle={counts.filter(c => c.value).length > 1 ? 3 : 0} stroke="none" cornerRadius={4}>{counts.map(c => <Cell key={c.name} fill={c.color} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer> : <div className="donut-empty" />}
      <div className="donut-label"><strong>{records.length}</strong><small>Assessments</small></div>
    </div><div className="chart-legend">{counts.map(c => <div key={c.name}><i style={{ background: c.color }} />{c.name}<strong>{c.value}</strong></div>)}</div></>}
    {view === 'trend' && (scores.length ? <div className="trend"><ResponsiveContainer width="100%" height="100%"><AreaChart data={scores} margin={{ left: 6, right: 6, top: 18, bottom: 10 }}><XAxis dataKey="timestamp" hide /><Tooltip labelFormatter={value => formatDate(String(value))} /><Area dataKey="overall_score" name="Provisional score (%)" stroke="#7362E5" fill="#e9e3ff" strokeWidth={2} type="monotone" dot={{ r: 3 }} /></AreaChart></ResponsiveContainer></div> : <Empty title="No scored reports">Completed reports will appear here.</Empty>)}
  </Card>
}

export function Dashboard({ records, system, regulations, loading, error, systemError }: { records: Assessment[]; system?: System; regulations: Regulation[]; loading: boolean; error: string; systemError: string }) {
  const assessed = records.filter(row => row.overall_score != null)
  const average = assessed.length ? assessed.reduce((acc, row) => acc + (row.overall_score ?? 0), 0) / assessed.length : null
  const stats = [
    { label: 'Total assessments', value: records.length, icon: ClipboardCheck, style: 'violet', note: 'Assessment history' },
    { label: 'Average provisional score', value: average === null ? '—' : `${average.toFixed(1)}%`, icon: Gauge, style: 'mint', note: 'From scored reports' },
    { label: 'In progress', value: records.filter(row => active(row.status)).length, icon: Layers3, style: 'peach', note: 'Queued or running' },
  ]
  return <div className="dashboard-grid">
    <div className="dashboard-main">
      <header className="dashboard-heading"><div><p className="eyebrow">WORKSPACE OVERVIEW</p><h1>Dashboard</h1><p>Monitor policy assessments and regulatory readiness.</p></div><Button asChild><Link to="/new"><Plus size={16} /> New assessment</Link></Button></header>
      <section className="welcome">
        <div className="welcome-copy"><span className="welcome-label"><ShieldCheck size={15} /> COMPLIANCE WORKSPACE</span><h2>Know where you stand.</h2><p>Assess your policies against GDPR and trace every finding to its evidence.</p><Button variant="white" asChild><Link to="/new">Start an assessment <ArrowRight size={15} /></Link></Button></div>
        <div className="hero-orbit orbit-one" /><div className="hero-orbit orbit-two" /><div className="hero-orbit orbit-three" />
        <img className="hero-image" src="/regulations/gdpr.png" alt="" />
        <span className="hero-spark spark-one">✦</span><span className="hero-spark spark-two">✧</span>
      </section>
      {error && <ErrorNotice>{error}</ErrorNotice>}
      <div className="stats-grid">{stats.map(stat => <Card className="stat-card" key={stat.label}><span className={`icon-tile ${stat.style}`}><stat.icon size={18} /></span><span>{stat.label}</span><strong>{loading || error ? '—' : stat.value}</strong><small>{stat.note}</small></Card>)}</div>
      <section><div className="section-heading"><div><h2>Regulatory frameworks</h2><p>Browse available and upcoming assessment frameworks.</p></div><Link className="text-link" to="/library">View library <ArrowRight size={14} /></Link></div>
        <FrameworkCards available={new Set(regulations.filter(item => item.available).map(item => item.id))} />
      </section>
      <Card className="recent-card"><div className="section-heading"><div><h2>Recent assessments</h2><p>Open a report or track a running job.</p></div><Link className="text-link" to="/history">View history <ArrowRight size={14} /></Link></div>
        {loading ? <Loading label="Loading assessments" /> : error ? null : <AssessmentTable rows={records.slice(0, 4)} />}
      </Card>
    </div>
    <aside className="dashboard-rail" aria-label="Compliance insights">
      <div className="rail-title"><h2>Insights</h2><span className="quiet-tag">WORKSPACE</span></div>
      {loading ? <Card className="rail-card"><Loading label="Loading insights" /></Card> : !error && <ComplianceChart records={records} />}
      <Card className="rail-card"><header className="panel-heading"><div><h2>AI providers</h2><p>Activity in this backend process</p></div><span className="icon-tile mint tiny"><Activity size={15} /></span></header>
        {system ? <ProviderList providers={system.providers} /> : systemError ? <ErrorNotice>{systemError}</ErrorNotice> : <Loading label="Loading provider data" />}
        <Link className="text-link rail-link" to="/health">System health <ArrowRight size={13} /></Link>
      </Card>
      <Card className="rail-card activity-card"><header className="panel-heading"><div><h2>Assessment activity</h2><p>Latest workspace updates</p></div><span className="icon-tile violet tiny"><Layers3 size={15} /></span></header>
        {records.length ? <div className="activity-list">{records.slice(0, 4).map(row => <Link key={row.job_id} to={assessmentLink(row)}><span className={`activity-icon ${row.status === 'COMPLETED' ? 'mint' : 'violet'}`}>{row.status === 'COMPLETED' ? <Check size={14} /> : <ArrowDownRight size={14} />}</span><div><strong>{row.policy_name || 'GDPR assessment'}</strong><small>{formatDate(row.timestamp)}</small></div></Link>)}</div> : <p className="empty-inline">No assessment activity yet.</p>}
      </Card>
    </aside>
  </div>
}
