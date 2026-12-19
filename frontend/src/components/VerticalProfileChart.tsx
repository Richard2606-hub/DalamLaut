import React from 'react'
import { Activity } from 'lucide-react'
import type { AssimilateResponse } from '../types'

interface VerticalProfileChartProps {
  data: AssimilateResponse
  probeCell: { iy: number; ix: number }
}

export const VerticalProfileChart: React.FC<VerticalProfileChartProps> = ({ data, probeCell }) => {
  const { iy, ix } = probeCell
  const depths = data.grid.depths_m
  const truth = depths.map((_, k) => data.fields.truth_temp_3d[k][iy][ix])
  const clim = depths.map((_, k) => data.fields.clim_mean_3d[k][iy][ix])
  const p90 = depths.map((_, k) => data.fields.clim_p90_3d[k][iy][ix])
  const primaryMean = depths.map((_, k) => data.fields.primary_mean_3d[k][iy][ix])
  const primaryStd = depths.map((_, k) => data.fields.primary_std_3d[k][iy][ix])
  const compareMean = depths.map((_, k) => data.fields.compare_mean_3d[k][iy][ix])
  const samples = data.fields.primary_samples_3d.map((s) => depths.map((_, k) => s[k][iy][ix]))

  const mldTrue = data.fields.mld_truth[iy][ix]
  const mldPred = data.fields.mld_primary[iy][ix]
  const z20True = data.fields.z20_truth[iy][ix]
  const z20Pred = data.fields.z20_primary[iy][ix]
  const distArgo = data.observations.dist_to_argo_km[iy][ix]

  // Focus upper 500 m for sharp thermocline + MHW visibility (while showing full shape)
  const maxDepthPlot = 500
  const plotIndices = depths.map((d, i) => ({ d, i })).filter((x) => x.d <= maxDepthPlot)

  const W = 440
  const H = 310
  const padL = 46
  const padR = 16
  const padT = 18
  const padB = 34
  const plotW = W - padL - padR
  const plotH = H - padT - padB

  const tMin = 7
  const tMax = 33
  const xOfT = (t: number) => padL + ((Math.max(tMin, Math.min(tMax, t)) - tMin) / (tMax - tMin)) * plotW
  const yOfZ = (z: number) => padT + (Math.min(z, maxDepthPlot) / maxDepthPlot) * plotH

  const pathOf = (vals: number[]) =>
    plotIndices
      .map(({ d, i }, idx) => `${idx === 0 ? 'M' : 'L'}${xOfT(vals[i]).toFixed(1)},${yOfZ(d).toFixed(1)}`)
      .join(' ')

  // 90% credible band polygon (mean +/- 1.645 std)
  const upperPts = plotIndices.map(({ d, i }) => `${xOfT(primaryMean[i] + 1.645 * primaryStd[i]).toFixed(1)},${yOfZ(d).toFixed(1)}`)
  const lowerPts = [...plotIndices]
    .reverse()
    .map(({ d, i }) => `${xOfT(primaryMean[i] - 1.645 * primaryStd[i]).toFixed(1)},${yOfZ(d).toFixed(1)}`)
  const bandPath = `M${upperPts.join(' L')} L${lowerPts.join(' L')} Z`

  // Shaded MHW exceedance region where Truth > p90
  const mhwSegments = plotIndices
    .filter(({ i }) => truth[i] > p90[i])
    .map(({ d, i }) => ({ d, t0: p90[i], t1: truth[i] }))

  return (
    <div className="glass-panel rounded-2xl p-4 flex flex-col gap-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">Vertical Temperature Profile (0–500 m)</h3>
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            Cell ({data.grid.lats[iy].toFixed(2)}°N, {data.grid.lons[ix].toFixed(2)}°E) · Distance to nearest Argo:{' '}
            <span className="text-emerald-300 font-mono">{distArgo.toFixed(0)} km</span>
          </p>
        </div>
        <div className="text-right text-[11px] font-mono text-slate-300">
          <div>
            MLD: <span className="text-white">{mldTrue.toFixed(0)}m</span> vs{' '}
            <span className="text-cyan-300">{mldPred.toFixed(0)}m</span>
          </div>
          <div>
            20°C Z20: <span className="text-white">{z20True.toFixed(0)}m</span> vs{' '}
            <span className="text-cyan-300">{z20Pred.toFixed(0)}m</span>
          </div>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto bg-slate-950/70 rounded-xl border border-slate-800/80">
        {/* Grid lines */}
        {[10, 15, 20, 25, 30].map((t) => (
          <g key={`t-${t}`}>
            <line x1={xOfT(t)} y1={padT} x2={xOfT(t)} y2={padT + plotH} stroke="rgba(148,163,184,0.12)" />
            <text x={xOfT(t)} y={H - 12} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">
              {t}°C
            </text>
          </g>
        ))}
        {[0, 50, 100, 150, 200, 300, 400, 500].map((z) => (
          <g key={`z-${z}`}>
            <line x1={padL} y1={yOfZ(z)} x2={padL + plotW} y2={yOfZ(z)} stroke="rgba(148,163,184,0.12)" />
            <text x={padL - 6} y={yOfZ(z) + 3} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
              {z}m
            </text>
          </g>
        ))}

        {/* Highlight MHW depth bars */}
        {mhwSegments.map((seg, idx) => (
          <rect
            key={idx}
            x={xOfT(seg.t0)}
            y={yOfZ(seg.d) - 4}
            width={Math.max(2, xOfT(seg.t1) - xOfT(seg.t0))}
            height={8}
            fill="rgba(244, 63, 94, 0.28)"
            rx={2}
          />
        ))}

        {/* MLD & 20°C isotherm depth guides */}
        <line
          x1={padL}
          y1={yOfZ(mldTrue)}
          x2={padL + plotW}
          y2={yOfZ(mldTrue)}
          stroke="rgba(56, 189, 248, 0.35)"
          strokeDasharray="3 3"
        />
        <text x={padL + 4} y={yOfZ(mldTrue) - 3} fill="#7dd3fc" fontSize="9" fontFamily="monospace">
          MLD {mldTrue.toFixed(0)}m
        </text>
        <line
          x1={padL}
          y1={yOfZ(z20True)}
          x2={padL + plotW}
          y2={yOfZ(z20True)}
          stroke="rgba(251, 191, 36, 0.35)"
          strokeDasharray="3 3"
        />
        <text x={padL + 4} y={yOfZ(z20True) - 3} fill="#fcd34d" fontSize="9" fontFamily="monospace">
          20°C Iso {z20True.toFixed(0)}m
        </text>

        {/* 90% credible interval shaded band */}
        <path d={bandPath} fill="rgba(6, 182, 212, 0.22)" />

        {/* Individual diffusion spaghetti samples */}
        {samples.slice(0, 5).map((s, idx) => (
          <path key={idx} d={pathOf(s)} fill="none" stroke="rgba(34, 211, 238, 0.32)" strokeWidth="1" />
        ))}

        {/* Climatology & Hobday p90 threshold */}
        <path d={pathOf(clim)} fill="none" stroke="#64748b" strokeWidth="1.2" strokeDasharray="4 3" />
        <path d={pathOf(p90)} fill="none" stroke="#fb7185" strokeWidth="1.3" strokeDasharray="3 2" />

        {/* Regression comparison baseline */}
        <path d={pathOf(compareMean)} fill="none" stroke="#a78bfa" strokeWidth="1.8" />

        {/* PhyDA-Ocean posterior mean */}
        <path d={pathOf(primaryMean)} fill="none" stroke="#22d3ee" strokeWidth="2.2" />

        {/* Truth */}
        <path d={pathOf(truth)} fill="none" stroke="#ffffff" strokeWidth="2.2" />
      </svg>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-slate-300">
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-white inline-block" /> Truth
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-cyan-400 inline-block" /> {data.metrics.primary.method_name} + 90% CI
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-violet-400 inline-block" /> {data.metrics.compare.method_name}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-rose-400 border-b border-dashed inline-block" /> Hobday p90 MHW Threshold
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-slate-500 inline-block" /> Climatology
        </span>
      </div>
    </div>
  )
}
