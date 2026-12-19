import type { AssimilateParams, AssimilateResponse, ExperimentsSuite, MetadataResponse } from './types'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`API error (${res.status}): ${text}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  getHealth: () => fetchJson<{ status: string; models_ready: boolean; conformal_scale: number; n_methods: number }>('/api/health'),
  getMetadata: () => fetchJson<MetadataResponse>('/api/metadata'),
  assimilate: (params: AssimilateParams) =>
    fetchJson<AssimilateResponse>('/api/assimilate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    }),
  getExperimentsSuite: (forceRerun = false) =>
    fetchJson<ExperimentsSuite>(`/api/experiments/suite?force_rerun=${forceRerun ? 'true' : 'false'}`),
  runCustomE7: (payload: { basin_id: string; event_id: string; csv_text?: string; withhold_fraction?: number; n_samples?: number }) =>
    fetchJson<ExperimentsSuite['E7']>('/api/experiments/e7/custom', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getSampleArgoCsv: (basinId = 'south_china_sea', eventId = 'scs_2020_mhw') =>
    fetchJson<{ filename: string; csv_text: string; n_floats: number }>(
      `/api/sample-argo-csv?basin_id=${encodeURIComponent(basinId)}&event_id=${encodeURIComponent(eventId)}`
    ),
}
