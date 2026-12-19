import React, { useState } from 'react'
import {
  CheckCircle2,
  Copy,
  Download,
  FlaskConical,
  RefreshCw,
  Upload,
  AlertCircle,
} from 'lucide-react'
import { api } from '../api'
import type { ExperimentsSuite } from '../types'

interface ResearchBenchmarksProps {
  suite: ExperimentsSuite | null
  loading: boolean
  onRefreshSuite: (forceRerun: boolean) => void
}

type ExpTab = 'E1' | 'E2' | 'E3' | 'E4' | 'E5' | 'E6' | 'E7' | 'EXPORT'

const METHOD_COLORS: Record<string, string> = {
  oi: '#94a3b8',
  dineof: '#64748b',
  unet: '#a78bfa',
  varnet4d: '#c084fc',
  unet_ensemble: '#f472b6',
  cond_diffusion: '#fb923c',
  dps_plain: '#facc15',
  sda: '#38bdf8',
  phyda_ocean: '#22d3ee',
}

const METHOD_SHORT: Record<string, string> = {
  climatology_persistence: 'Clim+Pers',
  oi: 'OI',
  dineof: 'DINEOF',
  unet: 'U-Net',
  convlstm: 'ConvLSTM',
  varnet4d: '4DVarNet',
  mc_dropout: 'MC-Drop',
  unet_ensemble: 'Deep Ens',
  cond_diffusion: 'CondDiff',
  dps_plain: 'Plain DPS',
  sda: 'SDA',
  phyda_ocean: 'PhyDA-Ocean',
}

export const ResearchBenchmarks: React.FC<ResearchBenchmarksProps> = ({ suite, loading, onRefreshSuite }) => {
  const [tab, setTab] = useState<ExpTab>('E1')
  const [specDepth, setSpecDepth] = useState<'50m' | '150m'>('50m')
  const [e7Result, setE7Result] = useState<ExperimentsSuite['E7'] | null>(null)
  const [csvText, setCsvText] = useState('')
  const [e7Loading, setE7Loading] = useState(false)
  const [e7Error, setE7Error] = useState<string | null>(null)
  const [copiedMsg, setCopiedMsg] = useState<string | null>(null)

  if (loading && !suite) {
    return (
      <div className="glass-panel rounded-2xl p-10 flex flex-col items-center justify-center gap-3 text-center">
        <RefreshCw className="w-7 h-7 text-cyan-400 animate-spin" />
        <div className="text-sm font-semibold text-white">Running Full E1–E7 Research Benchmark Suite…</div>
        <p className="text-xs text-slate-400 max-w-md">
          Evaluating all 12 methods across sparsity/cloud sweeps, 2D wavenumber spectra, 3D marine heatwave volumes,
          PhyDA-Ocean ablations, HYCOM/ORAS5 transfer, and 20% withheld Argo validation.
        </p>
      </div>
    )
  }

  if (!suite) return null

  const activeE7 = e7Result ?? suite.E7

  const handleLoadSampleCsv = async () => {
    setE7Error(null)
    try {
      const res = await api.getSampleArgoCsv('south_china_sea', 'scs_2020_mhw')
      setCsvText(res.csv_text)
    } catch (err) {
      setE7Error(err instanceof Error ? err.message : 'Failed to fetch sample CSV')
    }
  }

  const handleRunCustomE7 = async () => {
    setE7Loading(true)
    setE7Error(null)
    try {
      const res = await api.runCustomE7({
        basin_id: 'south_china_sea',
        event_id: 'scs_2020_mhw',
        csv_text: csvText.trim() || undefined,
        withhold_fraction: 0.2,
        n_samples: 12,
      })
      setE7Result(res)
    } catch (err) {
      setE7Error(err instanceof Error ? err.message : 'E7 validation failed')
    } finally {
      setE7Loading(false)
    }
  }

  const handleCopy = (text: string, label: string) => {
    navigator.clipboard.writeText(text)
    setCopiedMsg(label)
    setTimeout(() => setCopiedMsg(null), 2000)
  }

  const handleDownload = (content: string, filename: string, mime = 'text/plain') => {
    const blob = new Blob([content], { type: mime })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    a.click()
    URL.revokeObjectURL(url)
  }

  const tabs: { id: ExpTab; label: string }[] = [
    { id: 'E1', label: 'E1: 12-Method Benchmark & Stats' },
    { id: 'E2', label: 'E2: Sparsity & Cloud Sweeps' },
    { id: 'E3', label: 'E3: Wavenumber Spectra & MLD' },
    { id: 'E4', label: 'E4: 3D MHW Events' },
    { id: 'E5', label: 'E5: PhyDA Ablations' },
    { id: 'E6', label: 'E6: Basin & HYCOM Transfer' },
    { id: 'E7', label: 'E7: Withheld Argo / CSV' },
    { id: 'EXPORT', label: 'IEEE LaTeX / Export' },
  ]

  return (
    <div className="flex flex-col gap-4">
      {/* Hypothesis H1-H5 Verification Board */}
      <div className="glass-panel rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-cyan-400" />
            <div>
              <h2 className="text-sm font-semibold text-white">
                Pre-Registered Hypotheses Verification Board (H1–H5)
              </h2>
              <p className="text-xs text-slate-400">
                Primary pre-registered metrics: <span className="text-cyan-300 font-mono">100 m CRPS = {suite.E1.primary_metrics.crps_100m_phyda.toFixed(3)}°C</span> ·{' '}
                <span className="text-amber-300 font-mono">SCS Subsurface MHW CSI = {suite.E1.primary_metrics.subsurface_mhw_csi_phyda.toFixed(3)}</span>
              </p>
            </div>
          </div>
          <button
            onClick={() => onRefreshSuite(true)}
            disabled={loading}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-cyan-500/20 text-cyan-200 border border-cyan-500/40 hover:bg-cyan-500/30 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Re-run Full E1–E7 Suite
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-5 gap-2.5">
          {suite.hypotheses.map((h) => (
            <div
              key={h.id}
              className={`rounded-xl p-3 border flex flex-col justify-between gap-2 ${
                h.status === 'SUPPORTED'
                  ? 'bg-emerald-950/25 border-emerald-500/35'
                  : 'bg-amber-950/25 border-amber-500/35'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-1">
                  <span className="font-mono text-xs font-bold text-white">{h.id}</span>
                  <span
                    className={`flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full ${
                      h.status === 'SUPPORTED'
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-amber-500/20 text-amber-300'
                    }`}
                  >
                    {h.status === 'SUPPORTED' ? (
                      <CheckCircle2 className="w-3 h-3" />
                    ) : (
                      <AlertCircle className="w-3 h-3" />
                    )}
                    {h.status}
                  </span>
                </div>
                <div className="text-xs font-semibold text-slate-100 mt-1">{h.title}</div>
                <p className="text-[11px] text-slate-300 mt-1 leading-snug">{h.evidence}</p>
              </div>
              <div className="pt-2 border-t border-slate-800/70 text-[10px] font-mono text-slate-400">
                <div>Target: {h.target}</div>
                <div className="text-cyan-300">Obs: {h.observed}</div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Experiment Selector Tabs */}
      <div className="flex flex-wrap gap-1.5">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`px-3 py-1.5 rounded-xl text-xs font-medium border transition cursor-pointer ${
              tab === t.id
                ? 'bg-cyan-500/25 text-cyan-100 border-cyan-400/60 shadow-sm'
                : 'bg-slate-900/80 text-slate-400 border-slate-800 hover:text-slate-200'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* ==================== E1: ALL 12 METHODS + STATS ==================== */}
      {tab === 'E1' && (
        <div className="flex flex-col gap-4">
          <div className="glass-panel rounded-2xl p-4">
            <h3 className="text-sm font-semibold text-white mb-1">{suite.E1.title}</h3>
            <p className="text-xs text-slate-400 mb-3">
              Comparing all 12 classical, regression DL, uncertainty regression, and diffusion methods across accuracy,
              calibration, spectral realism, physical stability, 3D MHW detection, and GPU-seconds trade-off.
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Method</th>
                    <th className="py-2 px-2">Family</th>
                    <th className="py-2 px-2 text-right">3D RMSE ↓</th>
                    <th className="py-2 px-2 text-right text-cyan-300">100m CRPS ↓</th>
                    <th className="py-2 px-2 text-right">90% Cov</th>
                    <th className="py-2 px-2 text-right">&lt;100km Spec</th>
                    <th className="py-2 px-2 text-right text-amber-300">Sub MHW CSI ↑</th>
                    <th className="py-2 px-2 text-right">MLD MAE</th>
                    <th className="py-2 px-2 text-right">Inv % ↓</th>
                    <th className="py-2 pl-2 text-right">GPU-s</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {suite.E1.methods.map((m) => {
                    const isPhyda = m.method_id === 'phyda_ocean'
                    return (
                      <tr key={m.method_id} className={isPhyda ? 'bg-cyan-950/35 text-cyan-100 font-semibold' : 'text-slate-200 hover:bg-slate-900/40'}>
                        <td className="py-2 pr-3 font-sans">{m.method_name}</td>
                        <td className="py-2 px-2 font-sans text-[11px] text-slate-400">{m.family}</td>
                        <td className="py-2 px-2 text-right">{m.rmse_3d.toFixed(3)}</td>
                        <td className="py-2 px-2 text-right text-cyan-300">{m.crps_100m.toFixed(3)}</td>
                        <td className="py-2 px-2 text-right">
                          <span className={m.coverage_90_pct >= 85 && m.coverage_90_pct <= 95 ? 'text-emerald-300' : 'text-slate-400'}>
                            {m.coverage_90_pct.toFixed(1)}%
                          </span>
                        </td>
                        <td className="py-2 px-2 text-right">
                          <span className={m.spectral_ratio_sub100km >= 0.8 && m.spectral_ratio_sub100km <= 1.2 ? 'text-emerald-300' : 'text-rose-300'}>
                            {m.spectral_ratio_sub100km.toFixed(2)}
                          </span>
                        </td>
                        <td className="py-2 px-2 text-right text-amber-300">{m.mhw_csi_subsurface.toFixed(3)}</td>
                        <td className="py-2 px-2 text-right">{m.mld_mae_m.toFixed(1)}m</td>
                        <td className="py-2 px-2 text-right">
                          <span className={m.density_inversion_cell_pct <= 0.2 ? 'text-emerald-300' : 'text-rose-300'}>
                            {m.density_inversion_cell_pct.toFixed(2)}%
                          </span>
                        </td>
                        <td className="py-2 pl-2 text-right text-slate-400">{m.estimated_gpu_sec.toFixed(2)}s</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Statistical Tests + Compute Trade-Off */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="glass-panel rounded-2xl p-4">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-cyan-400 mb-2">
                Paired Block Bootstrap, Wilcoxon &amp; Holm-Bonferroni Tests (PhyDA-Ocean vs Baselines)
              </h4>
              <div className="text-xs text-slate-300 mb-2.5 flex flex-wrap gap-3 font-mono">
                <span>
                  Friedman (CRPS@100m): χ²={suite.E1.statistics.friedman_crps_100m.chi2}, p=
                  {suite.E1.statistics.friedman_crps_100m.p_value}, Nemenyi CD=
                  {suite.E1.statistics.friedman_crps_100m.nemenyi_cd}
                </span>
                <span>
                  Friedman (MHW CSI): χ²={suite.E1.statistics.friedman_mhw_csi.chi2}, p=
                  {suite.E1.statistics.friedman_mhw_csi.p_value}
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] font-mono">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 text-left">
                      <th className="py-1.5 pr-2 font-sans">Baseline</th>
                      <th className="py-1.5 px-2 text-right">ΔCRPS 100m [95% CI]</th>
                      <th className="py-1.5 px-2 text-right">p_Holm</th>
                      <th className="py-1.5 px-2 text-right">ΔMHW CSI [95% CI]</th>
                      <th className="py-1.5 pl-2 text-right">p_Holm</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {suite.E1.statistics.pairwise_vs_phyda.map((row) => (
                      <tr key={row.baseline_id}>
                        <td className="py-1.5 pr-2 font-sans text-slate-200">{row.baseline_name}</td>
                        <td className="py-1.5 px-2 text-right text-cyan-300">
                          {row.crps_100m_diff.toFixed(3)} [{row.crps_100m_ci[0].toFixed(3)}, {row.crps_100m_ci[1].toFixed(3)}]
                        </td>
                        <td className="py-1.5 px-2 text-right text-emerald-300">{row.crps_100m_p_holm.toFixed(3)}</td>
                        <td className="py-1.5 px-2 text-right text-amber-300">
                          {row.mhw_csi_diff >= 0 ? '+' : ''}
                          {row.mhw_csi_diff.toFixed(3)} [{row.mhw_csi_ci[0].toFixed(3)}, {row.mhw_csi_ci[1].toFixed(3)}]
                        </td>
                        <td className="py-1.5 pl-2 text-right text-emerald-300">{row.mhw_csi_p_holm.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Compute vs Accuracy/CSI Pareto Scatter */}
            <div className="glass-panel rounded-2xl p-4">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-cyan-400 mb-1">
                Compute Cost vs Subsurface MHW CSI Pareto Trade-off (Section 6.4)
              </h4>
              <p className="text-[11px] text-slate-400 mb-2">
                Diffusion costs more GPU-seconds than single-pass regression — latent space keeps PhyDA-Ocean fast while maximizing 3D MHW CSI.
              </p>
              <svg viewBox="0 0 380 206" className="w-full h-auto bg-slate-950/75 rounded-xl border border-slate-800">
                <line x1="48" y1="158" x2="360" y2="158" stroke="#334155" />
                <line x1="48" y1="158" x2="48" y2="16" stroke="#334155" />
                {[0.2, 0.4, 0.6, 0.8].map((tick) => {
                  const ty = 152 - tick * 130
                  return (
                    <g key={`csi-${tick}`}>
                      <line x1="48" y1={ty} x2="360" y2={ty} stroke="rgba(148,163,184,0.10)" />
                      <text x="43" y={ty + 3} textAnchor="end" fill="#94a3b8" fontSize="8" fontFamily="monospace">
                        {tick.toFixed(1)}
                      </text>
                    </g>
                  )
                })}
                <text x="204" y="196" textAnchor="middle" fill="#94a3b8" fontSize="9.5">
                  Estimated Compute Cost (GPU-seconds / reconstruction)
                </text>
                <text x="14" y="88" textAnchor="middle" fill="#94a3b8" fontSize="9.5" transform="rotate(-90 14 88)">
                  Subsurface MHW CSI ↑
                </text>
                {(() => {
                  const maxGpu = Math.max(2.5, ...suite.E1.methods.map((m) => m.estimated_gpu_sec))
                  const labelOffsets: Record<string, [number, number]> = {
                    phyda_ocean: [9, -4],
                    varnet4d: [8, -7],
                    unet: [8, 7],
                    oi: [10, 14],
                    sda: [8, 12],
                    dps_plain: [-58, -8],
                  }
                  return (
                    <>
                      {[0, maxGpu * 0.5, maxGpu].map((gt, idx) => (
                        <text
                          key={idx}
                          x={52 + (gt / maxGpu) * 296}
                          y="172"
                          textAnchor="middle"
                          fill="#94a3b8"
                          fontSize="8"
                          fontFamily="monospace"
                        >
                          {gt.toFixed(1)}s
                        </text>
                      ))}
                      {suite.E1.methods.map((m) => {
                        const x = 52 + (m.estimated_gpu_sec / maxGpu) * 296
                        const y = 152 - Math.min(1, m.mhw_csi_subsurface) * 130
                        const isPhyda = m.method_id === 'phyda_ocean'
                        const off = labelOffsets[m.method_id]
                        return (
                          <g key={m.method_id}>
                            <circle
                              cx={x}
                              cy={y}
                              r={isPhyda ? 6.5 : 4.2}
                              fill={isPhyda ? '#22d3ee' : METHOD_COLORS[m.method_id] || '#94a3b8'}
                              stroke={isPhyda ? '#ffffff' : 'none'}
                              strokeWidth="1.5"
                            />
                            {off && (
                              <text
                                x={x + off[0]}
                                y={y + off[1]}
                                fill={isPhyda ? '#67e8f9' : '#cbd5e1'}
                                fontSize="8.5"
                                fontFamily="monospace"
                              >
                                {METHOD_SHORT[m.method_id] || m.method_id}
                              </text>
                            )}
                          </g>
                        )
                      })}
                    </>
                  )
                })()}
              </svg>
            </div>
          </div>
        </div>
      )}

      {/* ==================== E2: SPARSITY & CLOUD SWEEPS ==================== */}
      {tab === 'E2' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Sparsity Sweep */}
          <div className="glass-panel rounded-2xl p-4">
            <h3 className="text-sm font-semibold text-white">Argo Sparsity Dial Sweep (25% → 200%, 60% Cloud)</h3>
            <p className="text-xs text-slate-400 mb-3">
              100 m CRPS (°C, lower is better) as Argo float density varies — PhyDA-Ocean adapts without retraining.
            </p>
            <svg viewBox="0 0 380 220" className="w-full h-auto bg-slate-950/75 rounded-xl border border-slate-800">
              <line x1="44" y1="184" x2="358" y2="184" stroke="#334155" />
              <line x1="44" y1="184" x2="44" y2="18" stroke="#334155" />
              {(() => {
                const rows = suite.E2.sparsity_sweep
                const maxVal = Math.max(
                  0.65,
                  ...rows.flatMap((r) => suite.E2.methods_compared.map((mid) => r.methods[mid]?.crps_100m || 0))
                )
                return (
                  <>
                    {[0.25, 0.5, 0.75, 1.0].map((frac) => {
                      const v = maxVal * frac
                      const y = 180 - frac * 155
                      return (
                        <g key={`sp-y-${frac}`}>
                          <line x1="44" y1={y} x2="358" y2={y} stroke="rgba(148,163,184,0.10)" />
                          <text x="40" y={y + 3} textAnchor="end" fill="#94a3b8" fontSize="8" fontFamily="monospace">
                            {v.toFixed(2)}
                          </text>
                        </g>
                      )
                    })}
                    {rows.map((r, i) => {
                      const x = 58 + (i / Math.max(rows.length - 1, 1)) * 285
                      return (
                        <text key={r.argo_sparsity_pct} x={x} y="202" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
                          {r.argo_sparsity_pct}% ({r.n_argo_floats})
                        </text>
                      )
                    })}
                    {suite.E2.methods_compared.map((mid) => {
                      const pts = rows.map((r, i) => ({
                        x: 58 + (i / Math.max(rows.length - 1, 1)) * 285,
                        y: 180 - ((r.methods[mid]?.crps_100m || 0) / maxVal) * 155,
                      }))
                      const isPhyda = mid === 'phyda_ocean'
                      return (
                        <g key={mid}>
                          <path
                            d={pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}
                            fill="none"
                            stroke={METHOD_COLORS[mid] || '#94a3b8'}
                            strokeWidth={isPhyda ? 2.8 : 1.5}
                          />
                          {pts.map((p, idx) => (
                            <circle key={idx} cx={p.x} cy={p.y} r={isPhyda ? 3.5 : 2.3} fill={METHOD_COLORS[mid] || '#94a3b8'} />
                          ))}
                        </g>
                      )
                    })}
                    <text x="14" y="102" textAnchor="middle" fill="#94a3b8" fontSize="9.5" transform="rotate(-90 14 102)">
                      100 m CRPS (°C) ↓
                    </text>
                  </>
                )
              })()}
            </svg>
            <div className="flex flex-wrap gap-3 mt-2.5 text-[11px]">
              {suite.E2.methods_compared.map((mid) => (
                <span key={mid} className="flex items-center gap-1.5 text-slate-300 font-mono">
                  <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: METHOD_COLORS[mid] }} />
                  {METHOD_SHORT[mid] || mid}
                </span>
              ))}
            </div>
          </div>

          {/* Cloud Sweep */}
          <div className="glass-panel rounded-2xl p-4">
            <h3 className="text-sm font-semibold text-white">Satellite Cloud-Fraction Dial Sweep (20% → 80% Cloud)</h3>
            <p className="text-xs text-slate-400 mb-3">
              3D Temperature RMSE (°C) under worsening tropical convective cloud cover (fixed 100% Argo density).
            </p>
            <svg viewBox="0 0 380 220" className="w-full h-auto bg-slate-950/75 rounded-xl border border-slate-800">
              <line x1="44" y1="184" x2="358" y2="184" stroke="#334155" />
              <line x1="44" y1="184" x2="44" y2="18" stroke="#334155" />
              {(() => {
                const rows = suite.E2.cloud_sweep
                const maxVal = Math.max(
                  0.85,
                  ...rows.flatMap((r) => suite.E2.methods_compared.map((mid) => r.methods[mid]?.rmse_3d || 0))
                )
                return (
                  <>
                    {[0.25, 0.5, 0.75, 1.0].map((frac) => {
                      const v = maxVal * frac
                      const y = 180 - frac * 155
                      return (
                        <g key={`sp-y-${frac}`}>
                          <line x1="44" y1={y} x2="358" y2={y} stroke="rgba(148,163,184,0.10)" />
                          <text x="40" y={y + 3} textAnchor="end" fill="#94a3b8" fontSize="8" fontFamily="monospace">
                            {v.toFixed(2)}
                          </text>
                        </g>
                      )
                    })}
                    {rows.map((r, i) => {
                      const x = 58 + (i / Math.max(rows.length - 1, 1)) * 285
                      return (
                        <text key={r.cloud_fraction_pct} x={x} y="202" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
                          {r.cloud_fraction_pct}% cloud
                        </text>
                      )
                    })}
                    {suite.E2.methods_compared.map((mid) => {
                      const pts = rows.map((r, i) => ({
                        x: 58 + (i / Math.max(rows.length - 1, 1)) * 285,
                        y: 180 - ((r.methods[mid]?.rmse_3d || 0) / maxVal) * 155,
                      }))
                      const isPhyda = mid === 'phyda_ocean'
                      return (
                        <g key={mid}>
                          <path
                            d={pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}
                            fill="none"
                            stroke={METHOD_COLORS[mid] || '#94a3b8'}
                            strokeWidth={isPhyda ? 2.8 : 1.5}
                          />
                          {pts.map((p, idx) => (
                            <circle key={idx} cx={p.x} cy={p.y} r={isPhyda ? 3.5 : 2.3} fill={METHOD_COLORS[mid] || '#94a3b8'} />
                          ))}
                        </g>
                      )
                    })}
                    <text x="14" y="102" textAnchor="middle" fill="#94a3b8" fontSize="9.5" transform="rotate(-90 14 102)">
                      3D RMSE (°C) ↓
                    </text>
                  </>
                )
              })()}
            </svg>
          </div>
        </div>
      )}

      {/* ==================== E3: WAVENUMBER SPECTRA & MLD REALISM ==================== */}
      {tab === 'E3' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="glass-panel rounded-2xl p-4">
            <div className="flex items-center justify-between mb-2">
              <div>
                <h3 className="text-sm font-semibold text-white">Spectral Ratio E_pred(k) / E_truth(k) vs Wavelength</h3>
                <p className="text-xs text-slate-400">Shaded emerald band = H2 target [0.8, 1.2] at &lt;100 km mesoscale</p>
              </div>
              <div className="flex gap-1">
                {(['50m', '150m'] as const).map((d) => (
                  <button
                    key={d}
                    onClick={() => setSpecDepth(d)}
                    className={`px-2 py-1 rounded text-xs font-mono cursor-pointer ${
                      specDepth === d ? 'bg-cyan-500/25 text-cyan-200 border border-cyan-400/50' : 'bg-slate-900 text-slate-400 border border-slate-700'
                    }`}
                  >
                    {d}
                  </button>
                ))}
              </div>
            </div>
            <svg viewBox="0 0 380 220" className="w-full h-auto bg-slate-950/75 rounded-xl border border-slate-800">
              {/* Target band 0.8 - 1.2 (y scale 0..1.6) */}
              <rect
                x="44"
                y={184 - (1.2 / 1.6) * 160}
                width="316"
                height={((1.2 - 0.8) / 1.6) * 160}
                fill="rgba(16, 185, 129, 0.14)"
              />
              <line x1="44" y1={184 - (1.0 / 1.6) * 160} x2="360" y2={184 - (1.0 / 1.6) * 160} stroke="#10b981" strokeDasharray="3 3" />
              <line x1="44" y1="184" x2="360" y2="184" stroke="#334155" />
              <line x1="44" y1="184" x2="44" y2="18" stroke="#334155" />
              {[0.4, 0.8, 1.0, 1.2, 1.6].map((rVal) => (
                <text key={rVal} x="39" y={187 - (rVal / 1.6) * 160} textAnchor="end" fill="#94a3b8" fontSize="8.5" fontFamily="monospace">
                  {rVal.toFixed(1)}
                </text>
              ))}
              {suite.E3.results.map((entry) => {
                const sp = specDepth === '50m' ? entry.spectral_50m : entry.spectral_150m
                const nPts = sp.ratio_curve.length
                const isPhyda = entry.method_id === 'phyda_ocean'
                return (
                  <path
                    key={entry.method_id}
                    d={sp.ratio_curve
                      .map((rv, i) => {
                        const x = 52 + (i / Math.max(nPts - 1, 1)) * 298
                        const y = 184 - (Math.min(1.6, Math.max(0, rv)) / 1.6) * 160
                        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
                      })
                      .join(' ')}
                    fill="none"
                    stroke={METHOD_COLORS[entry.method_id] || '#94a3b8'}
                    strokeWidth={isPhyda ? 2.8 : 1.4}
                  />
                )
              })}
              <text x="200" y="208" textAnchor="middle" fill="#94a3b8" fontSize="9.5">
                Increasing Wavenumber k (Large Scales → Sub-100 km Mesoscale Eddies)
              </text>
            </svg>
          </div>

          <div className="glass-panel rounded-2xl p-4">
            <h3 className="text-sm font-semibold text-white mb-2">MLD, 20°C Isotherm &amp; Sub-100 km Realism Table</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-left">
                    <th className="py-2 pr-2 font-sans">Method</th>
                    <th className="py-2 px-2 text-right">50m Ratio</th>
                    <th className="py-2 px-2 text-right">150m Ratio</th>
                    <th className="py-2 px-2 text-right">MLD MAE ↓</th>
                    <th className="py-2 px-2 text-right">Z20 MAE ↓</th>
                    <th className="py-2 pl-2 text-right">Inv % ↓</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {suite.E3.results.map((r) => (
                    <tr key={r.method_id} className={r.method_id === 'phyda_ocean' ? 'bg-cyan-950/35 text-cyan-100 font-semibold' : 'text-slate-200'}>
                      <td className="py-2 pr-2 font-sans">{r.method_name}</td>
                      <td className="py-2 px-2 text-right">{r.spectral_50m.sub100km_ratio.toFixed(2)}</td>
                      <td className="py-2 px-2 text-right">{r.spectral_150m.sub100km_ratio.toFixed(2)}</td>
                      <td className="py-2 px-2 text-right">{r.mld_mae_m.toFixed(1)} m</td>
                      <td className="py-2 px-2 text-right">{r.z20_mae_m.toFixed(1)} m</td>
                      <td className="py-2 pl-2 text-right">{r.density_inversion_cell_pct.toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ==================== E4: 3D MARINE HEATWAVE EVENTS ==================== */}
      {tab === 'E4' && (
        <div className="flex flex-col gap-4">
          {suite.E4.events.map((ev) => (
            <div key={ev.event_id} className="glass-panel rounded-2xl p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    {ev.event_name} ({ev.basin_name}, {ev.year})
                  </h3>
                  <p className="text-xs text-slate-400">{ev.summary}</p>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs font-mono">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 text-left">
                      <th className="py-2 pr-2 font-sans">Method</th>
                      <th className="py-2 px-2 text-right text-amber-300">Sub MHW CSI ↑</th>
                      <th className="py-2 px-2 text-right">POD ↑</th>
                      <th className="py-2 px-2 text-right">FAR ↓</th>
                      <th className="py-2 px-2 text-right">Pred Vol (km³)</th>
                      <th className="py-2 px-2 text-right">Vol Err % ↓</th>
                      <th className="py-2 px-2 text-right">Max Depth</th>
                      <th className="py-2 pl-2 text-right">OHC RMSE ↓</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {ev.methods.map((m) => (
                      <tr key={m.method_id} className={m.method_id === 'phyda_ocean' ? 'bg-cyan-950/35 text-cyan-100 font-semibold' : 'text-slate-200'}>
                        <td className="py-2 pr-2 font-sans">{m.method_name}</td>
                        <td className="py-2 px-2 text-right text-amber-300">{m.mhw_csi_subsurface.toFixed(3)}</td>
                        <td className="py-2 px-2 text-right">{m.mhw_pod_subsurface.toFixed(3)}</td>
                        <td className="py-2 px-2 text-right">{m.mhw_far_subsurface.toFixed(3)}</td>
                        <td className="py-2 px-2 text-right">{m.mhw_volume_pred_km3.toLocaleString()}</td>
                        <td className="py-2 px-2 text-right">{m.mhw_volume_rel_err_pct.toFixed(1)}%</td>
                        <td className="py-2 px-2 text-right">
                          {m.mhw_max_depth_pred_m}m <span className="text-slate-500">({m.mhw_max_depth_true_m}m)</span>
                        </td>
                        <td className="py-2 pl-2 text-right">{m.ohc_anom_rmse_mj_m2.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* ==================== E5: PHYDA-OCEAN ABLATIONS ==================== */}
      {tab === 'E5' && (
        <div className="glass-panel rounded-2xl p-4">
          <h3 className="text-sm font-semibold text-white mb-1">{suite.E5.title}</h3>
          <p className="text-xs text-slate-400 mb-3">
            Systematic ablation of every PhyDA-Ocean architectural component: Latent VAE vs Pixel space, TEOS-10 Static
            Stability, Steric SSH Consistency, Learned ObsErrorNet, SDA Temporal Window, Conformal Calibration, and Guidance Scale.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 text-left">
                  <th className="py-2 pr-3 font-sans">Ablation Configuration</th>
                  <th className="py-2 px-2 text-right">3D RMSE ↓</th>
                  <th className="py-2 px-2 text-right text-cyan-300">100m CRPS ↓</th>
                  <th className="py-2 px-2 text-right">90% Cov</th>
                  <th className="py-2 px-2 text-right">&lt;100km Spec</th>
                  <th className="py-2 px-2 text-right text-amber-300">Sub MHW CSI ↑</th>
                  <th className="py-2 px-2 text-right">Density Inv % ↓</th>
                  <th className="py-2 px-2 text-right">MLD MAE</th>
                  <th className="py-2 pl-2 text-right">GPU-s</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {suite.E5.ablations.map((ab) => (
                  <tr
                    key={ab.ablation_id}
                    className={ab.ablation_id === 'full' ? 'bg-cyan-950/35 text-cyan-100 font-semibold' : 'text-slate-200 hover:bg-slate-900/40'}
                  >
                    <td className="py-2 pr-3 font-sans">{ab.label}</td>
                    <td className="py-2 px-2 text-right">{ab.rmse_3d.toFixed(3)}</td>
                    <td className="py-2 px-2 text-right text-cyan-300">{ab.crps_100m.toFixed(3)}</td>
                    <td className="py-2 px-2 text-right">{ab.coverage_90_pct.toFixed(1)}%</td>
                    <td className="py-2 px-2 text-right">{ab.spectral_ratio_sub100km.toFixed(2)}</td>
                    <td className="py-2 px-2 text-right text-amber-300">{ab.mhw_csi_subsurface.toFixed(3)}</td>
                    <td className="py-2 px-2 text-right">
                      <span className={ab.density_inversion_cell_pct <= 0.2 ? 'text-emerald-300' : 'text-rose-400 font-semibold'}>
                        {ab.density_inversion_cell_pct.toFixed(2)}%
                      </span>
                    </td>
                    <td className="py-2 px-2 text-right">{ab.mld_mae_m.toFixed(1)}m</td>
                    <td className="py-2 pl-2 text-right text-slate-400">{ab.estimated_gpu_sec.toFixed(2)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ==================== E6: TRANSFER TESTS (RQ5) ==================== */}
      {tab === 'E6' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="glass-panel rounded-2xl p-4">
            <h3 className="text-sm font-semibold text-white mb-1">Region-Held-Out Zero-Shot Transfer</h3>
            <p className="text-xs text-slate-400 mb-3">
              Models trained strictly on Western Pacific + Eastern Indian Ocean boxes, tested zero-shot on Southeast Asian marginal seas.
            </p>
            <div className="space-y-3">
              {suite.E6.region_transfer.map((reg) => (
                <div key={reg.basin_id} className="bg-slate-950/70 border border-slate-800 rounded-xl p-3">
                  <div className="text-xs font-semibold text-cyan-300 mb-2">{reg.basin_name}</div>
                  <div className="grid grid-cols-5 gap-2 text-[11px] font-mono">
                    {suite.E6.methods_compared.map((mid) => {
                      const v = reg.methods[mid]
                      return (
                        <div
                          key={mid}
                          className={`p-2 rounded-lg border ${
                            mid === 'phyda_ocean' ? 'bg-cyan-950/40 border-cyan-500/40 text-cyan-100' : 'bg-slate-900/70 border-slate-800 text-slate-300'
                          }`}
                        >
                          <div className="text-[10px] text-slate-400 truncate">{METHOD_SHORT[mid] || mid}</div>
                          <div className="mt-1">CRPS {v?.crps_100m.toFixed(3)}</div>
                          <div className="text-amber-300">CSI {v?.mhw_csi_subsurface.toFixed(2)}</div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-4">
            <h3 className="text-sm font-semibold text-white mb-1">Different-Model Truth Transfer (GLORYS → HYCOM/ORAS5)</h3>
            <p className="text-xs text-slate-400 mb-3">
              Tests robustness when the true ocean follows distinct HYCOM/ORAS5 stratification (+14 m deeper thermocline &amp; stronger mode-2 eddies).
            </p>
            <div className="space-y-3">
              {suite.E6.model_transfer.map((mt) => (
                <div key={mt.model_source} className="bg-slate-950/70 border border-slate-800 rounded-xl p-3">
                  <div className="text-xs font-semibold text-amber-300 mb-2">{mt.label}</div>
                  <table className="w-full text-[11px] font-mono">
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-800 text-left">
                        <th className="py-1 font-sans">Method</th>
                        <th className="py-1 text-right">RMSE</th>
                        <th className="py-1 text-right">100m CRPS</th>
                        <th className="py-1 text-right">MHW CSI</th>
                        <th className="py-1 text-right">90% Cov</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {suite.E6.methods_compared.map((mid) => {
                        const v = mt.methods[mid]
                        return (
                          <tr key={mid} className={mid === 'phyda_ocean' ? 'text-cyan-200 font-semibold' : 'text-slate-300'}>
                            <td className="py-1.5 font-sans">{METHOD_SHORT[mid] || mid}</td>
                            <td className="py-1.5 text-right">{v?.rmse_3d.toFixed(3)}</td>
                            <td className="py-1.5 text-right">{v?.crps_100m.toFixed(3)}</td>
                            <td className="py-1.5 text-right text-amber-300">{v?.mhw_csi_subsurface.toFixed(3)}</td>
                            <td className="py-1.5 text-right">{v?.coverage_90_pct.toFixed(1)}%</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ==================== E7: REAL-DATA 20% WITHHELD ARGO + CSV UPLOAD ==================== */}
      {tab === 'E7' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="glass-panel rounded-2xl p-4 flex flex-col gap-3">
            <div>
              <h3 className="text-sm font-semibold text-white">{activeE7.title}</h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Assimilated: <span className="text-emerald-300 font-mono">{activeE7.n_assimilated_floats} floats</span> ·
                Withheld (20%): <span className="text-rose-300 font-mono">{activeE7.n_withheld_floats} floats ({activeE7.withheld_float_ids.join(', ')})</span>
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-left">
                    <th className="py-2 pr-2 font-sans">Method</th>
                    <th className="py-2 px-2 text-right">Withheld RMSE ↓</th>
                    <th className="py-2 px-2 text-right text-cyan-300">Withheld CRPS ↓</th>
                    <th className="py-2 px-2 text-right">Withheld Cov90</th>
                    <th className="py-2 pl-2 text-right">MHW CSI ↑</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {activeE7.methods.map((m) => (
                    <tr key={m.method_id} className={m.method_id === 'phyda_ocean' ? 'bg-cyan-950/35 text-cyan-100 font-semibold' : 'text-slate-200'}>
                      <td className="py-2 pr-2 font-sans">{m.method_name}</td>
                      <td className="py-2 px-2 text-right">{m.withheld_rmse.toFixed(3)}</td>
                      <td className="py-2 px-2 text-right text-cyan-300">{m.withheld_crps.toFixed(3)}</td>
                      <td className="py-2 px-2 text-right">{m.withheld_coverage_90_pct.toFixed(1)}%</td>
                      <td className="py-2 pl-2 text-right text-amber-300">{m.mhw_csi_subsurface.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Real Argo CSV Uploader */}
            <div className="bg-slate-950/75 border border-slate-800 rounded-xl p-3 flex flex-col gap-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-white flex items-center gap-1.5">
                  <Upload className="w-3.5 h-3.5 text-cyan-400" />
                  Upload / Paste Real Argo Profile CSV (float_id,lat,lon,depth_m,temp_c)
                </div>
                <button
                  onClick={handleLoadSampleCsv}
                  className="text-[11px] px-2 py-1 rounded bg-slate-800 text-cyan-300 hover:bg-slate-700 cursor-pointer"
                >
                  Load Sample SEA Argo CSV
                </button>
              </div>
              <textarea
                value={csvText}
                onChange={(e) => setCsvText(e.target.value)}
                rows={4}
                placeholder="float_id,lat,lon,depth_m,temp_c&#10;WMO-5904101,10.5,112.4,0,30.2&#10;..."
                className="w-full rounded-lg bg-slate-900 border border-slate-700 p-2 text-[11px] font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
              />
              {e7Error && <div className="text-xs text-rose-400">{e7Error}</div>}
              <button
                onClick={handleRunCustomE7}
                disabled={e7Loading}
                className="self-start px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500 text-slate-950 hover:bg-cyan-400 disabled:opacity-50 cursor-pointer"
              >
                {e7Loading ? 'Running 20% Withheld Validation…' : 'Run E7 Withheld Argo Assimilation'}
              </button>
            </div>
          </div>

          {/* Withheld Float Vertical Profile Comparison */}
          <div className="glass-panel rounded-2xl p-4">
            <h3 className="text-sm font-semibold text-white mb-1">Withheld Float Vertical Profile Reconstruction</h3>
            {activeE7.profile_comparisons.length > 0 ? (
              (() => {
                const phydaProf = activeE7.profile_comparisons.find((p) => p.method_id === 'phyda_ocean') || activeE7.profile_comparisons[0]
                const unetProf = activeE7.profile_comparisons.find((p) => p.method_id === 'unet')
                const oiProf = activeE7.profile_comparisons.find((p) => p.method_id === 'oi')
                const plotIdx = phydaProf.depths.map((d, i) => ({ d, i })).filter((x) => x.d <= 500)
                const xT = (t: number) => 46 + ((Math.max(7, Math.min(33, t)) - 7) / 26) * 316
                const yZ = (z: number) => 18 + (z / 500) * 238
                const pLine = (vals: number[]) =>
                  plotIdx.map(({ d, i }, idx) => `${idx === 0 ? 'M' : 'L'}${xT(vals[i]).toFixed(1)},${yZ(d).toFixed(1)}`).join(' ')
                const band = `M${plotIdx.map(({ d, i }) => `${xT(phydaProf.pred_q95[i]).toFixed(1)},${yZ(d).toFixed(1)}`).join(' L')} L${[...plotIdx]
                  .reverse()
                  .map(({ d, i }) => `${xT(phydaProf.pred_q05[i]).toFixed(1)},${yZ(d).toFixed(1)}`)
                  .join(' L')} Z`
                return (
                  <>
                    <p className="text-xs text-slate-400 mb-3">
                      Blind withheld float <span className="font-mono text-rose-300">{phydaProf.float_id}</span> at (
                      {phydaProf.lat.toFixed(2)}°N, {phydaProf.lon.toFixed(2)}°E) — never seen during assimilation!
                    </p>
                    <svg viewBox="0 0 380 285" className="w-full h-auto bg-slate-950/75 rounded-xl border border-slate-800">
                      {[10, 15, 20, 25, 30].map((t) => (
                        <g key={t}>
                          <line x1={xT(t)} y1="18" x2={xT(t)} y2="256" stroke="rgba(148,163,184,0.12)" />
                          <text x={xT(t)} y="274" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
                            {t}°C
                          </text>
                        </g>
                      ))}
                      {[0, 100, 200, 300, 400, 500].map((z) => (
                        <g key={z}>
                          <line x1="46" y1={yZ(z)} x2="362" y2={yZ(z)} stroke="rgba(148,163,184,0.12)" />
                          <text x="40" y={yZ(z) + 3} textAnchor="end" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
                            {z}m
                          </text>
                        </g>
                      ))}
                      <path d={band} fill="rgba(6, 182, 212, 0.25)" />
                      {oiProf && <path d={pLine(oiProf.pred_mean)} fill="none" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="3 3" />}
                      {unetProf && <path d={pLine(unetProf.pred_mean)} fill="none" stroke="#a78bfa" strokeWidth="1.8" />}
                      <path d={pLine(phydaProf.pred_mean)} fill="none" stroke="#22d3ee" strokeWidth="2.3" />
                      {plotIdx.map(({ d, i }) => (
                        <circle key={i} cx={xT(phydaProf.obs_temps[i])} cy={yZ(d)} r="3.4" fill="#fb7185" stroke="#ffffff" strokeWidth="1" />
                      ))}
                    </svg>
                    <div className="flex flex-wrap gap-4 mt-2.5 text-[11px] text-slate-300">
                      <span className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-full bg-rose-400 inline-block" /> Withheld Argo Obs
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="w-3 h-0.5 bg-cyan-400 inline-block" /> PhyDA-Ocean + 90% CI
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="w-3 h-0.5 bg-violet-400 inline-block" /> U-Net
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="w-3 h-0.5 bg-slate-400 inline-block" /> OI
                      </span>
                    </div>
                  </>
                )
              })()
            ) : (
              <p className="text-xs text-slate-400">No withheld profiles available.</p>
            )}
          </div>
        </div>
      )}

      {/* ==================== IEEE EXPORT ==================== */}
      {tab === 'EXPORT' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="glass-panel rounded-2xl p-4 flex flex-col gap-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">IEEE LaTeX Benchmark Table</h3>
              <div className="flex gap-1.5">
                <button
                  onClick={() => handleCopy(suite.ieee_latex, 'LaTeX copied')}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-slate-800 text-cyan-300 hover:bg-slate-700 cursor-pointer"
                >
                  <Copy className="w-3.5 h-3.5" /> Copy
                </button>
                <button
                  onClick={() => handleDownload(suite.ieee_latex, 'dalamlaut_ieee_table.tex')}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-cyan-500/20 text-cyan-200 border border-cyan-500/40 hover:bg-cyan-500/30 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" /> .tex
                </button>
              </div>
            </div>
            <pre className="bg-slate-950/90 border border-slate-800 rounded-xl p-3 text-[11px] font-mono text-slate-200 overflow-x-auto max-h-80">
              {suite.ieee_latex}
            </pre>
          </div>

          <div className="glass-panel rounded-2xl p-4 flex flex-col gap-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Markdown Results &amp; Full JSON Export</h3>
              <div className="flex gap-1.5">
                <button
                  onClick={() => handleCopy(suite.ieee_markdown, 'Markdown copied')}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-slate-800 text-cyan-300 hover:bg-slate-700 cursor-pointer"
                >
                  <Copy className="w-3.5 h-3.5" /> Copy MD
                </button>
                <button
                  onClick={() => handleDownload(JSON.stringify(suite, null, 2), 'dalamlaut_e1_e7_results.json', 'application/json')}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs bg-cyan-500/20 text-cyan-200 border border-cyan-500/40 hover:bg-cyan-500/30 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" /> Full JSON
                </button>
              </div>
            </div>
            {copiedMsg && <div className="text-xs text-emerald-400">{copiedMsg} to clipboard!</div>}
            <pre className="bg-slate-950/90 border border-slate-800 rounded-xl p-3 text-[11px] font-mono text-slate-200 overflow-x-auto max-h-80">
              {suite.ieee_markdown}
            </pre>
          </div>
        </div>
      )}
    </div>
  )
}
