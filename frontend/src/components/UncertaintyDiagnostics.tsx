import React from 'react'
import { BarChart3 } from 'lucide-react'
import type { MethodMetrics } from '../types'

interface UncertaintyDiagnosticsProps {
  primary: MethodMetrics
  compare: MethodMetrics
}

export const UncertaintyDiagnostics: React.FC<UncertaintyDiagnosticsProps> = ({ primary, compare }) => {
  // 1. Spread-Skill chart
  const ssMax = Math.max(
    0.8,
    ...primary.spread_skill.map((d) => Math.max(d.spread, d.skill_rmse)),
    ...compare.spread_skill.map((d) => Math.max(d.spread, d.skill_rmse))
  )

  // 2. Error vs Depth chart (up to 500 m)
  const depthRowsP = primary.error_vs_depth.filter((r) => r.depth_m <= 500)
  const depthRowsC = compare.error_vs_depth.filter((r) => r.depth_m <= 500)
  const errMaxDepth = Math.max(
    0.6,
    ...depthRowsP.map((r) => Math.max(r.rmse, r.spread)),
    ...depthRowsC.map((r) => Math.max(r.rmse, r.spread))
  )

  // 3. Error vs Argo distance
  const distRowsP = primary.error_vs_argo_dist
  const distRowsC = compare.error_vs_argo_dist
  const errMaxDist = Math.max(
    0.6,
    ...distRowsP.map((r) => Math.max(r.rmse, r.spread)),
    ...distRowsC.map((r) => Math.max(r.rmse, r.spread))
  )

  return (
    <div className="glass-panel rounded-2xl p-4 flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-cyan-400" />
          <div>
            <h3 className="text-sm font-semibold text-white">
              Uncertainty Calibration &amp; Error Structure Diagnostics (RQ3 &amp; Section 6.4)
            </h3>
            <p className="text-xs text-slate-400">
              {primary.method_name} (cyan) vs {compare.method_name} (violet)
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono">
          <span className="text-cyan-300">
            CRPS@100m: {primary.crps_100m.toFixed(3)}°C · Cov90: {primary.coverage_90_pct.toFixed(1)}%
          </span>
          <span className="text-violet-300">
            vs {compare.crps_100m.toFixed(3)}°C · {compare.coverage_90_pct.toFixed(1)}%
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
        {/* 1. Spread-Skill */}
        <div className="bg-slate-950/75 border border-slate-800/80 rounded-xl p-3">
          <div className="text-xs font-semibold text-white">Spread–Skill Reliability</div>
          <div className="text-[10px] text-slate-400 mb-2">Dashed diagonal = perfect calibration</div>
          <svg viewBox="0 0 220 175" className="w-full h-auto">
            <line x1="34" y1="145" x2="202" y2="15" stroke="#475569" strokeDasharray="3 3" strokeWidth="1" />
            <line x1="34" y1="145" x2="202" y2="145" stroke="#334155" />
            <line x1="34" y1="145" x2="34" y2="15" stroke="#334155" />
            <text x="118" y="168" textAnchor="middle" fill="#94a3b8" fontSize="9">
              Ensemble Spread σ (°C)
            </text>
            <text x="12" y="80" textAnchor="middle" fill="#94a3b8" fontSize="9" transform="rotate(-90 12 80)">
              RMSE (°C)
            </text>
            {primary.spread_skill.length > 1 && (
              <path
                d={primary.spread_skill
                  .map(
                    (pt, idx) =>
                      `${idx === 0 ? 'M' : 'L'}${(34 + (pt.spread / ssMax) * 168).toFixed(1)},${(
                        145 -
                        (pt.skill_rmse / ssMax) * 130
                      ).toFixed(1)}`
                  )
                  .join(' ')}
                fill="none"
                stroke="#22d3ee"
                strokeWidth="2"
              />
            )}
            {primary.spread_skill.map((pt, idx) => (
              <circle
                key={`p-${idx}`}
                cx={34 + (pt.spread / ssMax) * 168}
                cy={145 - (pt.skill_rmse / ssMax) * 130}
                r="3"
                fill="#22d3ee"
              />
            ))}
            {compare.spread_skill.map((pt, idx) => (
              <circle
                key={`c-${idx}`}
                cx={34 + (pt.spread / ssMax) * 168}
                cy={145 - (pt.skill_rmse / ssMax) * 130}
                r="3"
                fill="#a78bfa"
              />
            ))}
          </svg>
        </div>

        {/* 2. Rank Histogram */}
        <div className="bg-slate-950/75 border border-slate-800/80 rounded-xl p-3">
          <div className="text-xs font-semibold text-white">Rank Histogram (Talagrand)</div>
          <div className="text-[10px] text-slate-400 mb-2">Flat line (0.10) = well-calibrated ensemble</div>
          <svg viewBox="0 0 220 175" className="w-full h-auto">
            <line x1="28" y1="145" x2="206" y2="145" stroke="#334155" />
            <line x1="28" y1="145" x2="28" y2="15" stroke="#334155" />
            {/* Uniform 0.10 line (scale max 0.35) */}
            <line x1="28" y1={145 - (0.1 / 0.35) * 125} x2="206" y2={145 - (0.1 / 0.35) * 125} stroke="#f59e0b" strokeDasharray="3 3" />
            {primary.rank_histogram.map((val, i) => {
              const bw = 170 / primary.rank_histogram.length
              const h = Math.min(125, (val / 0.35) * 125)
              return (
                <rect
                  key={i}
                  x={32 + i * bw}
                  y={145 - h}
                  width={bw - 3}
                  height={h}
                  fill="rgba(34, 211, 238, 0.72)"
                  rx="2"
                />
              )
            })}
            <text x="118" y="168" textAnchor="middle" fill="#94a3b8" fontSize="9">
              Verification Rank Bin (1–10)
            </text>
          </svg>
        </div>

        {/* 3. Error & Spread vs Depth */}
        <div className="bg-slate-950/75 border border-slate-800/80 rounded-xl p-3">
          <div className="text-xs font-semibold text-white">Error &amp; Spread vs Depth</div>
          <div className="text-[10px] text-slate-400 mb-2">Solid = RMSE · Dashed = PhyDA σ</div>
          <svg viewBox="0 0 220 175" className="w-full h-auto">
            <line x1="36" y1="145" x2="204" y2="145" stroke="#334155" />
            <line x1="36" y1="145" x2="36" y2="15" stroke="#334155" />
            {[0, 150, 300, 500].map((d) => (
              <text key={d} x="32" y={18 + (d / 500) * 124} textAnchor="end" fill="#94a3b8" fontSize="8" fontFamily="monospace">
                {d}m
              </text>
            ))}
            <path
              d={depthRowsC
                .map(
                  (r, i) =>
                    `${i === 0 ? 'M' : 'L'}${(36 + (r.rmse / errMaxDepth) * 162).toFixed(1)},${(
                      18 +
                      (r.depth_m / 500) * 124
                    ).toFixed(1)}`
                )
                .join(' ')}
              fill="none"
              stroke="#a78bfa"
              strokeWidth="1.8"
            />
            <path
              d={depthRowsP
                .map(
                  (r, i) =>
                    `${i === 0 ? 'M' : 'L'}${(36 + (r.rmse / errMaxDepth) * 162).toFixed(1)},${(
                      18 +
                      (r.depth_m / 500) * 124
                    ).toFixed(1)}`
                )
                .join(' ')}
              fill="none"
              stroke="#22d3ee"
              strokeWidth="2"
            />
            <path
              d={depthRowsP
                .map(
                  (r, i) =>
                    `${i === 0 ? 'M' : 'L'}${(36 + (r.spread / errMaxDepth) * 162).toFixed(1)},${(
                      18 +
                      (r.depth_m / 500) * 124
                    ).toFixed(1)}`
                )
                .join(' ')}
              fill="none"
              stroke="#38bdf8"
              strokeDasharray="3 2"
              strokeWidth="1.5"
            />
            <text x="120" y="168" textAnchor="middle" fill="#94a3b8" fontSize="9">
              RMSE / Spread (°C, max {errMaxDepth.toFixed(2)})
            </text>
          </svg>
        </div>

        {/* 4. Error & Spread vs Distance to Nearest Argo Float */}
        <div className="bg-slate-950/75 border border-slate-800/80 rounded-xl p-3">
          <div className="text-xs font-semibold text-white">Spread vs Distance to Argo</div>
          <div className="text-[10px] text-slate-400 mb-2">Uncertainty honestly widens in voids (RQ3)</div>
          <svg viewBox="0 0 220 175" className="w-full h-auto">
            <line x1="34" y1="145" x2="204" y2="145" stroke="#334155" />
            <line x1="34" y1="145" x2="34" y2="15" stroke="#334155" />
            {distRowsP.length > 0 && (
              <>
                <path
                  d={distRowsP
                    .map(
                      (r, i) =>
                        `${i === 0 ? 'M' : 'L'}${(38 + (i / Math.max(distRowsP.length - 1, 1)) * 160).toFixed(1)},${(
                          145 -
                          (r.rmse / errMaxDist) * 122
                        ).toFixed(1)}`
                    )
                    .join(' ')}
                  fill="none"
                  stroke="#22d3ee"
                  strokeWidth="2"
                />
                <path
                  d={distRowsP
                    .map(
                      (r, i) =>
                        `${i === 0 ? 'M' : 'L'}${(38 + (i / Math.max(distRowsP.length - 1, 1)) * 160).toFixed(1)},${(
                          145 -
                          (r.spread / errMaxDist) * 122
                        ).toFixed(1)}`
                    )
                    .join(' ')}
                  fill="none"
                  stroke="#34d399"
                  strokeDasharray="4 2"
                  strokeWidth="2"
                />
                {distRowsP.map((r, i) => {
                  const x = 38 + (i / Math.max(distRowsP.length - 1, 1)) * 160
                  return (
                    <g key={r.bin_label}>
                      <circle cx={x} cy={145 - (r.spread / errMaxDist) * 122} r="3" fill="#34d399" />
                      <text x={x} y="158" textAnchor="middle" fill="#94a3b8" fontSize="7.5">
                        {r.bin_label.replace(' km', '')}
                      </text>
                    </g>
                  )
                })}
              </>
            )}
            <text x="120" y="171" textAnchor="middle" fill="#94a3b8" fontSize="8.5">
              Distance to Nearest Argo (km) · Green = σ
            </text>
          </svg>
        </div>
      </div>
    </div>
  )
}
