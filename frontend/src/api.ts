export interface Assessment {
  job_id: string
  regulation: string
  company_name: string | null
  policy_name: string | null
  status: string
  timestamp: string | null
  overall_score: number | null
  score_provisional?: boolean
  statistics: Record<string, number> | null
  report_ready: boolean
  result_ready: boolean
}

export interface Job {
  job_id: string
  document_name?: string
  failed_stage?: string
  company_name: string | null
  status: string
  stage: string
  current_article: number
  current_group: string
  completed_articles: number
  total_articles: number
  processed_obligations: number
  completed_obligations: number
  failed_obligations: number
  total_obligations: number
  progress_percent: number
  elapsed_seconds: number
  message: string
  error: string | null
  report_ready: boolean
  result_ready: boolean
}

export interface Obligation {
  obligation_id: string
  status: string
  confidence: number
  reason: string
  evidence: { chunk_id: string; quote: string; page?: number; section?: string }[]
}
export interface Group {
  group_id: string
  article_number: number
  principle: string
  condition_logic: string
  status: string
  reason?: string
  review_required?: boolean
  review_reason?: string
  sub_obligations: Obligation[]
}
export interface Article {
  assessment_role?: string
  contextual_reason?: string
  article_number: number
  article_title: string
  status: string
  groups: Group[]
}
export interface Report {
  company_name?: string
  policy_name?: string
  status: string
  overall_score?: number | null
  score_provisional?: boolean
  assessment_coverage?: number | null
  score_eligible_obligations?: number
  risk_level?: string
  executive_summary?: string
  statistics?: Record<string, number>
  article_results?: Record<string, Article>
  failed_articles?: number[]
  recommendations?: { article_number: number; group_id: string; priority: string; action: string }[]
}
export interface Provider {
  id: string
  configured: boolean
  selected: boolean
  model: string | null
  metrics: { requests: number; successes: number; failures: number; latency_seconds: number } | null
}
export interface System {
  status: string
  workers: number
  batch_size: number
  max_upload_bytes: number
  embedding_dimension: number
  query_cache: boolean
  providers: Provider[]
}
export interface Regulation {
  id: string
  available: boolean
  articles?: number
  obligations?: number
}

export class ApiError extends Error {
  constructor(message: string, public status: number) { super(message) }
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const timeout = AbortSignal.timeout(options?.method === 'POST' ? 120000 : 15000)
  const response = await fetch(`/api${path}`, { ...options, signal: options?.signal
    ? AbortSignal.any([options.signal, timeout]) : timeout })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    throw new ApiError(response.status < 500 && typeof detail === 'string' ? detail : `The backend returned HTTP ${response.status}.`, response.status)
  }
  return response.json() as Promise<T>
}

export const active = (status: string) => status === 'QUEUED' || status === 'RUNNING'
export const jobPath = (id: string) => `/analyze/${encodeURIComponent(id)}`

export async function exportJson(id: string) {
  const data = await api<Report>(`${jobPath(id)}/result`)
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `${id}.json`
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
