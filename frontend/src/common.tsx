import { useEffect, useState, type ReactNode } from 'react'
import { ArrowRight, CircleAlert, FileSearch, LoaderCircle } from 'lucide-react'
import { Link } from 'react-router-dom'
import { api, ApiError } from './api'
import { startPolling } from './polling'
import { Button } from './components/ui/button'
import { Card } from './components/ui/card'

export function useResource<T>(path: string, interval = 0, shouldPoll?: (data: T) => boolean, revision = '') {
  const [resource, setResource] = useState<{ path: string; data?: T; error: string; loading: boolean }>(
    { path, error: '', loading: true },
  )
  useEffect(() => {
    return startPolling({
      interval, shouldPoll,
      load: signal => api<T>(path, { signal }),
      onResult: data => setResource({ path, data, error: '', loading: false }),
      onError: problem => setResource(previous => ({
          path, data: previous.path === path ? previous.data : undefined, error: (problem as Error).message, loading: false,
      })),
      isTransient: problem => !(problem instanceof ApiError) || [408, 429, 500, 502, 503, 504].includes(problem.status),
    })
  }, [path, interval, shouldPoll, revision])
  return resource.path === path ? resource : { data: undefined, error: '', loading: true }
}

const statusNames: Record<string, string> = {
  COMPLETED: 'Completed', COMPLETED_WITH_FAILURES: 'Completed with failures', PARTIAL: 'Partial',
  FAILED: 'Failed', RUNNING: 'Running', QUEUED: 'Queued', MET: 'Met', NOT_MET: 'Not met',
  PARTIALLY_MET: 'Partially met', NOT_APPLICABLE: 'Not applicable', INSUFFICIENT_EVIDENCE: 'Insufficient evidence',
  CONFLICTING: 'Conflicting',
}
export const statusName = (status: string) => statusNames[status] || status.replaceAll('_', ' ')
export function Badge({ status }: { status: string }) {
  return <span className={`badge badge-${status.toLowerCase()}`}><span />{statusName(status)}</span>
}

export function Loading({ label = 'Loading workspace' }: { label?: string }) {
  return <div className="loading" role="status"><LoaderCircle className="animate-spin" size={18} />{label}</div>
}
export function ErrorNotice({ children }: { children: ReactNode }) {
  return <div className="error-notice" role="alert"><CircleAlert size={17} />{children}</div>
}
export function Empty({ title, children }: { title: string; children: ReactNode }) {
  return <div className="empty"><span className="icon-tile violet"><FileSearch size={20} /></span><strong>{title}</strong><p>{children}</p></div>
}
export function Heading({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return <header className="page-heading"><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p>{description}</p></header>
}
export const formats = new Set(['pdf', 'docx', 'pptx', 'txt', 'md', 'csv', 'xlsx'])
export const frameworks = [
  { id: 'gdpr', name: 'GDPR', region: 'European Union', description: 'General Data Protection Regulation', theme: 'purple', image: '/regulations/gdpr.png' },
  { id: 'hipaa', name: 'HIPAA', region: 'United States', description: 'Health information privacy and security', theme: 'rose', image: '/regulations/hipaa.png' },
  { id: 'rbi', name: 'RBI KYC', region: 'India', description: 'Know Your Customer directions', theme: 'green', image: '/regulations/rbi.png' },
] as const

export function FrameworkCards({ available, library = false }: { available: Set<string>; library?: boolean }) {
  return <div className="framework-grid">{frameworks.map(item => {
    const enabled = available.has(item.id)
    return <Card className={`framework-card ${item.theme}`} key={item.id}>
      <div className="framework-art"><span>{enabled ? 'AVAILABLE' : item.id === 'gdpr' ? 'UNAVAILABLE' : 'COMING SOON'}</span><img src={item.image} alt="" /></div>
      <div className="framework-copy"><small>{item.region}</small><h3>{item.name}</h3><p>{item.description}</p>
        {enabled && <Link className="text-link" to={library ? '/new?regulation=gdpr' : '/library#gdpr'}>{library ? 'Start assessment' : 'View framework'}<ArrowRight size={13} /></Link>}
      </div>
    </Card>
  })}</div>
}

export function NewButton({ children = 'New assessment' }: { children?: ReactNode }) {
  return <Button asChild><Link to="/new">{children}<ArrowRight size={16} /></Link></Button>
}

export function formatDate(timestamp: string | null) {
  const date = timestamp ? new Date(timestamp) : null
  return date && !Number.isNaN(date.getTime()) ? new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric', year: 'numeric' }).format(date) : '—'
}
