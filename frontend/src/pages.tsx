import { useEffect, useState, type FormEvent } from 'react'
import { Activity, ArrowLeft, ArrowRight, Check, ChevronDown, CircleCheck, Download, FileCode2, FileText, ScanLine, ShieldCheck, UploadCloud, X } from 'lucide-react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { active, api, exportJson, jobPath, type Assessment, type Job, type Regulation, type Report, type System } from './api'
import { Badge, Empty, ErrorNotice, formats, FrameworkCards, frameworks, Heading, Loading, NewButton, statusName, useResource } from './common'
import { AssessmentTable, ProviderList } from './dashboard'
import { Button } from './components/ui/button'
import { Card } from './components/ui/card'

export function Wizard({ regulations, system, onSubmitted }: { regulations: Regulation[]; system?: System; onSubmitted: () => void }) {
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const [step, setStep] = useState(params.get('regulation') === 'gdpr' ? 2 : 1)
  const [file, setFile] = useState<File>()
  const [company, setCompany] = useState('')
  const [policy, setPolicy] = useState('')
  const [start, setStart] = useState(1)
  const [end, setEnd] = useState<number | ''>('')
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const gdpr = regulations.find(item => item.id === 'gdpr' && item.available)

  function selectFile(next?: File) {
    setError('')
    if (!next) return
    if (!formats.has(next.name.split('.').pop()?.toLowerCase() || '')) { setError('Select a PDF, DOCX, PPTX, TXT, MD, CSV, or XLSX document.'); return }
    if (!next.size) { setError('The selected document is empty.'); return }
    if (system && next.size > system.max_upload_bytes) { setError('The selected document exceeds the configured upload limit.'); return }
    setFile(next)
    if (!policy) setPolicy(next.name.replace(/\.[^.]+$/, ''))
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!file || !gdpr || submitting) return
    if (!Number.isInteger(start) || start < 1 || (gdpr.articles && start > gdpr.articles) || (end !== '' && (!Number.isInteger(end) || end < start || (gdpr.articles && end > gdpr.articles)))) {
      setError('Choose a valid article range.'); return
    }
    setSubmitting(true)
    setError('')
    const body = new FormData()
    body.set('file', file)
    body.set('company_name', company.trim() || 'Target Organization')
    body.set('policy_name', policy.trim() || file.name)
    body.set('start_article', String(start))
    if (end !== '') body.set('end_article', String(end))
    try { const result = await api<{ job_id: string }>('/analyze', { method: 'POST', body }); onSubmitted(); navigate(`/analysis/${result.job_id}`) }
    catch (problem) { setError((problem as Error).message) }
    finally { setSubmitting(false) }
  }

  return <div className="page narrow"><Heading eyebrow="ASSESSMENTS" title="New assessment" description="Select a regulatory framework and upload the policy you want to assess." />
    <div className="steps"><span className={step === 1 ? 'selected' : ''}><i>{step === 2 ? <Check size={14} /> : '1'}</i> Framework</span><b /><span className={step === 2 ? 'selected' : ''}><i>2</i> Policy document</span></div>
    {step === 1 ? <Card className="page-card"><h2>Choose a regulation</h2><p className="muted">GDPR assessments are available in this workspace.</p>
      <div className="option-grid">{frameworks.map(item => <button key={item.id} disabled={item.id !== 'gdpr' || !gdpr} className={`framework-option ${item.theme}`} onClick={() => setStep(2)}>
        <img src={item.image} alt="" /><strong>{item.name}</strong><small>{item.description}</small><span>{item.id === 'gdpr' ? (gdpr ? 'Available' : 'Unavailable') : 'Coming soon'}</span>
      </button>)}</div></Card> :
      <Card className="page-card"><form onSubmit={submit}><div className="section-heading"><div><h2>Policy document</h2><p>Upload one document for GDPR analysis.</p></div><Badge status="GDPR" /></div>
        <div className={`drop-zone ${dragging ? 'dragging' : ''}`} onDragOver={event => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={event => { event.preventDefault(); setDragging(false); selectFile(event.dataTransfer.files[0]) }}>
          <span className="icon-tile violet"><UploadCloud size={23} /></span><strong>Drag your policy here</strong><p>PDF, DOCX, PPTX, TXT, MD, CSV, XLSX{system ? ` · Up to ${(system.max_upload_bytes / 1_048_576).toLocaleString()} MiB` : ''}</p>
          <label className="file-button">Browse files<input type="file" accept=".pdf,.docx,.pptx,.txt,.md,.csv,.xlsx" onChange={event => { selectFile(event.target.files?.[0]); event.target.value = '' }} /></label>
        </div>
        {file && <div className="file-selection"><FileText size={17} /><span>{file.name}</span><button type="button" aria-label="Remove file" onClick={() => setFile(undefined)}><X size={17} /></button></div>}
        <div className="form-grid"><label>Company name<input value={company} onChange={event => setCompany(event.target.value)} placeholder="Target organization" /></label><label>Policy title<input value={policy} onChange={event => setPolicy(event.target.value)} placeholder="Privacy policy" /></label>
          <label>Start article<input type="number" min={1} max={gdpr?.articles} value={start || ''} onChange={event => setStart(Number(event.target.value))} required /></label>
          <label>End article <small>Optional</small><input type="number" min={start || 1} max={gdpr?.articles} value={end} onChange={event => setEnd(event.target.value ? Number(event.target.value) : '')} placeholder={gdpr?.articles ? String(gdpr.articles) : 'Last article'} /></label></div>
        {error && <ErrorNotice>{error}</ErrorNotice>}
        <div className="form-actions"><Button type="button" variant="outline" onClick={() => setStep(1)}><ArrowLeft size={16} /> Back</Button><Button disabled={!file || !gdpr || submitting} type="submit">{submitting ? 'Submitting…' : 'Start analysis'}<ArrowRight size={16} /></Button></div>
      </form></Card>}
  </div>
}

const pollActiveJob = (job: Job) => active(job.status)

export function Analysis({ onFinished }: { onFinished: (update: (value: number) => number) => void }) {
  const { id = '' } = useParams()
  const navigate = useNavigate()
  const [retrying, setRetrying] = useState(false)
  const [retryError, setRetryError] = useState('')
  const [pollRevision, setPollRevision] = useState(0)
  const { data: job, error, loading } = useResource<Job>(`${jobPath(id)}/status`, 2000, pollActiveJob, String(pollRevision))
  useEffect(() => {
    if (!job || active(job.status)) return
    onFinished(value => value + 1)
    if (job.status !== 'FAILED' && job.result_ready) navigate(`/results/${id}`, { replace: true })
  }, [job, id, navigate, onFinished])
  async function retry() {
    setRetrying(true)
    setRetryError('')
    try {
      const result = await api<{ job_id: string }>(`${jobPath(id)}/retry`, { method: 'POST' })
      navigate(`/analysis/${result.job_id}`)
    } catch (problem) { setRetryError((problem as Error).message) }
    finally { setRetrying(false) }
  }
  const stage = job ? statusName(job.stage).toLowerCase() : ''
  return <div className="page narrow"><Heading eyebrow="ASSESSMENTS" title="Live analysis" description="Follow the assessment as obligations are processed." />
    <Card className="page-card"><div className="section-heading"><div><h2>{job?.company_name || 'Policy assessment'}</h2><p>{id}</p></div>{job && <Badge status={job.status} />}</div>
      {loading && <Loading label="Connecting to assessment" />}{error && <><ErrorNotice>{error}</ErrorNotice><Button variant="outline" onClick={() => setPollRevision(value => value + 1)}>Reconnect</Button></>}
      {job && <><div className="progress-copy"><span><Activity size={17} />{stage}</span><strong>{job.progress_percent.toFixed(1)}%</strong></div><progress max={100} value={job.progress_percent} aria-label="Assessment progress" />
        <div className="kpi-grid"><div><strong>{job.processed_obligations}/{job.total_obligations}</strong><span>Obligations processed</span></div><div><strong>{job.completed_obligations}</strong><span>Verdicts returned</span></div><div><strong>{job.failed_obligations}</strong><span>Technical failures</span></div><div><strong>{job.elapsed_seconds.toFixed(0)}s</strong><span>Elapsed</span></div></div>
        <p className="muted" aria-live="polite">{job.current_group ? `Article ${job.current_article} · Group ${job.current_group}. ` : ''}{job.message}</p>
        {job.error && <ErrorNotice>{job.error}</ErrorNotice>}
        {job.status === 'FAILED' && <><p className="muted">Document: {job.document_name || 'Policy document'} · Failed stage: {statusName(job.failed_stage || 'Unknown')}</p>
          <div className="form-actions"><Button onClick={retry} disabled={retrying}>{retrying ? 'Queuing retry…' : 'Retry analysis'}</Button><Button variant="outline" asChild><Link to="/new?regulation=gdpr">Upload another document</Link></Button></div>
          {retryError && <ErrorNotice>{retryError}</ErrorNotice>}
          {job.result_ready && <Link className="text-link" to={`/results/${id}`}>Inspect available results</Link>}
        </>}
        {!active(job.status) && <Link className="text-link" to="/history">Back to history <ArrowRight size={15} /></Link>}</>}
    </Card>
  </div>
}

function Downloads({ id, pdf, json }: { id: string; pdf: boolean; json: boolean }) {
  const [error, setError] = useState('')
  return <div><div className="download-actions">{json && <Button variant="outline" onClick={() => { setError(''); void exportJson(id).catch(problem => setError(problem.message)) }}><FileCode2 size={16} /> JSON</Button>}
    {pdf && <Button variant="outline" asChild><a href={`/api${jobPath(id)}/download`} download><Download size={16} /> PDF</a></Button>}</div>{error && <ErrorNotice>{error}</ErrorNotice>}</div>
}

export function Results() {
  const { id = '' } = useParams()
  const { data: job, error: jobError, loading: jobLoading } = useResource<Job>(`${jobPath(id)}/status`)
  const { data: report, error, loading } = useResource<Report>(`${jobPath(id)}/result`)
  const [filter, setFilter] = useState('all')
  const articles = Object.values(report?.article_results || {}).sort((a, b) => a.article_number - b.article_number)
  return <div className="page"><Heading eyebrow="ASSESSMENTS" title={report?.policy_name || 'Assessment results'} description={report?.company_name || 'Explore verdicts, evidence, and remediation guidance.'} />
    {(loading || jobLoading) && <Loading label="Loading assessment results" />}
    {job && active(job.status) ? <Card className="page-card"><Badge status={job.status} /><p className="muted">This assessment is still running.</p><Button asChild><Link to={`/analysis/${id}`}>Track progress</Link></Button></Card> : !report ? (error || jobError) && <ErrorNotice>{job?.error || error || jobError}</ErrorNotice> : <>
      <Card className="page-card"><div className="section-heading"><div><h2>Assessment summary</h2><p>{report.risk_level || 'GDPR assessment'}</p></div><Downloads id={id} pdf={Boolean(job?.report_ready)} json /></div>
        <div className="result-score"><span className="icon-tile violet"><ShieldCheck size={19} /></span><strong>{report.overall_score == null ? '—' : `${report.overall_score}%`}</strong><Badge status={job?.status || report.status} /></div>
        {report.score_provisional && <p>Provisional assessment</p>}
        {report.assessment_coverage != null && <p>Assessment coverage {report.assessment_coverage}%</p>}
        {report.score_eligible_obligations != null && <p>{report.score_eligible_obligations} score-eligible obligations</p>}
        {report.executive_summary && <p className="muted">{report.executive_summary}</p>}
        {!!report.failed_articles?.length && <ErrorNotice>Incomplete coverage in articles {report.failed_articles.join(', ')}.</ErrorNotice>}
      </Card>
      <Card className="page-card"><div className="section-heading"><div><h2>Article findings</h2><p>Expand an article to see individual obligations and citations.</p></div><label className="sr-only" htmlFor="verdict-filter">Filter verdicts</label><select id="verdict-filter" value={filter} onChange={event => setFilter(event.target.value)}><option value="all">All verdicts</option>{Object.keys(report.statistics || {}).map(status => <option value={status} key={status}>{statusName(status)}</option>)}</select></div>
        {articles.map(article => {
          const groups = (article.groups || []).filter(group => filter === 'all' || group.status === filter || group.sub_obligations.some(obligation => obligation.status === filter))
          if (!groups.length && filter !== 'all') return null
          return <details className="article" key={article.article_number}><summary><span className="article-no">{article.article_number}</span><strong>{article.article_title || `Article ${article.article_number}`}</strong><Badge status={article.status} /><ChevronDown size={17} /></summary>
            <div className="article-body">{groups.length ? groups.map(group => <section className="group" key={group.group_id}><div><h3>{group.principle || group.group_id}</h3><Badge status={group.status} /></div><small>{group.group_id} · {group.condition_logic}</small>
              {group.review_required && <ErrorNotice>{group.review_reason || 'Human review required.'}</ErrorNotice>}
              {group.reason && <p>{group.reason}</p>}{group.sub_obligations.map(obligation => <div className="obligation" key={obligation.obligation_id}><header><code>{obligation.obligation_id}</code><Badge status={obligation.status} /></header><p>{obligation.reason}</p>{obligation.evidence.map((citation, index) => <blockquote key={`${citation.chunk_id}-${index}`}><p>{citation.quote}</p><cite>{citation.section || (citation.page ? `Page ${citation.page}` : citation.chunk_id)}</cite></blockquote>)}</div>)}
            </section>) : <p className="muted">{article.contextual_reason || 'This article has no recorded requirement groups.'}</p>}</div>
          </details>
        })}
      </Card>
      <Card className="page-card"><h2>Recommendations</h2>{report.recommendations?.length ? <ul className="recommendations">{report.recommendations.map((item, index) => <li key={`${item.group_id}-${index}`}><small>{item.priority} · Article {item.article_number}</small><p>{item.action}</p></li>)}</ul> : <p className="muted">No recommendations were returned for this assessment.</p>}</Card>
    </>}
  </div>
}

export function Library({ regulations }: { regulations: Regulation[] }) {
  const { data, error, loading } = useResource<{ articles: { number: number; title: string; groups: number; obligations: number }[] }>('/regulations/gdpr')
  const [query, setQuery] = useState('')
  const articles = data?.articles.filter(article => `${article.number} ${article.title}`.toLowerCase().includes(query.trim().toLowerCase())) || []
  return <div className="page"><Heading eyebrow="REFERENCE" title="Regulatory library" description="Browse the frameworks and requirements available for policy assessment." />
    <FrameworkCards available={new Set(regulations.filter(item => item.available).map(item => item.id))} library />
    <Card id="gdpr" className="page-card"><div className="section-heading"><div><h2>GDPR articles</h2><p>{data ? `${data.articles.length} articles in the knowledge base` : 'European Union'}</p></div><input aria-label="Search articles" placeholder="Search articles…" value={query} onChange={event => setQuery(event.target.value)} /></div>
      {loading && <Loading label="Loading regulatory library" />}{error && <ErrorNotice>{error}</ErrorNotice>}
      {data && <div className="library-list">{articles.map(article => <div key={article.number}><span className="article-no">{article.number}</span><strong>{article.title}</strong><small>{article.groups} groups · {article.obligations} obligations</small></div>)}
        {!articles.length && <Empty title="No matching articles">Try a different article number or title.</Empty>}</div>}
    </Card>
  </div>
}

export function History({ records, loading, error }: { records: Assessment[]; loading: boolean; error: string }) {
  const [params, setParams] = useSearchParams()
  const [filter, setFilter] = useState('all')
  const query = params.get('q') || ''
  const rows = records.filter(row => (filter === 'all' || row.status === filter) && `${row.policy_name || ''} ${row.company_name || ''} ${row.regulation || 'GDPR'}`.toLowerCase().includes(query.trim().toLowerCase()))
  return <div className="page"><Heading eyebrow="ASSESSMENTS" title="Assessment history" description="Review saved assessments and download their reports." />
    <Card className="page-card"><div className="section-heading"><div><h2>Assessments</h2><p>{loading || error ? 'Workspace history' : `${rows.length} matching assessments`}</p></div><NewButton /></div>
      <div className="history-filters"><input aria-label="Filter assessments" value={query} onChange={event => setParams(event.target.value ? { q: event.target.value } : {}, { replace: true })} placeholder="Search by company or policy…" /><select aria-label="Assessment status" value={filter} onChange={event => setFilter(event.target.value)}><option value="all">All statuses</option>{[...new Set(records.map(row => row.status))].map(status => <option key={status} value={status}>{statusName(status)}</option>)}</select></div>
      {loading ? <Loading label="Loading history" /> : error ? <ErrorNotice>{error}</ErrorNotice> : <AssessmentTable rows={rows} tools={row => <Downloads id={row.job_id} pdf={row.report_ready} json={row.result_ready} />} />}
    </Card>
  </div>
}

export function Health({ system, error }: { system?: System; error: string }) {
  return <div className="page"><Heading eyebrow="SYSTEM" title="System health" description="Inspect backend availability and provider activity." />
    {error ? <ErrorNotice>{error}</ErrorNotice> : !system ? <Loading label="Loading health information" /> : <>
      <Card className="page-card"><div className="section-heading"><div><h2>Backend connection</h2><p>Live workspace API response</p></div><span className="provider-state"><CircleCheck size={16} /> Reachable</span></div><div className="kpi-grid"><div><strong>{system.workers}</strong><span>Analysis workers</span></div><div><strong>{system.batch_size}</strong><span>Groups per batch</span></div><div><strong>{system.embedding_dimension}</strong><span>Embedding dimension</span></div></div></Card>
      <Card className="page-card"><h2>AI providers</h2><p className="muted">Counters reflect requests observed since the backend process started.</p><ProviderList providers={system.providers} />
        {system.providers.filter(provider => provider.metrics?.requests).map(provider => <div className="provider-stat muted" key={provider.id}>{provider.model} · {provider.metrics!.requests} requests · {provider.metrics!.successes} successful · {provider.metrics!.failures} failed</div>)}</Card>
    </>}
  </div>
}

export function Settings({ system, autoRefresh, onRefresh }: { system?: System; autoRefresh: boolean; onRefresh: (value: boolean) => void }) {
  return <div className="page narrow"><Heading eyebrow="SYSTEM" title="Workspace settings" description="Manage display preferences and inspect the active analysis configuration." />
    <Card className="page-card"><div className="section-heading"><div><h2>Refresh workspace activity</h2><p>Refresh history and provider counters automatically.</p></div><label className="switch"><input type="checkbox" checked={autoRefresh} onChange={event => onRefresh(event.target.checked)} /><span /><span className="sr-only">Automatic workspace refresh</span></label></div></Card>
    <Card className="page-card"><div className="section-heading"><div><h2>Backend configuration</h2><p>Read-only values from the running backend.</p></div><ScanLine size={19} /></div>
      <dl className="settings-list"><div><dt>Analysis workers</dt><dd>{system?.workers ?? '—'}</dd></div><div><dt>Groups per batch</dt><dd>{system?.batch_size ?? '—'}</dd></div><div><dt>Regulatory query cache</dt><dd>{system ? (system.query_cache ? 'Enabled' : 'Disabled') : '—'}</dd></div><div><dt>Maximum upload</dt><dd>{system ? `${(system.max_upload_bytes / 1_048_576).toLocaleString()} MiB` : '—'}</dd></div></dl>
    </Card>
  </div>
}
