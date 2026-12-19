import React from 'react'
import { AlertTriangle, Compass, Flame, ShieldAlert, Waves } from 'lucide-react'
import type { AssimilateResponse, BasinMeta } from '../types'
import { cssGradient, rgbString, valueToRgb } from '../utils/colormaps'

interface MarineHeatwaveMonitorProps {
  data: AssimilateResponse
  basin?: BasinMeta
}

function riskBadge(probPct: number): { label: string; cls: string } {
  if (probPct >= 65) return { label: 'SEVERE / BLEACHING ALERT', cls: 'bg-rose-500/20 text-rose-200 border-rose-500/50' }
  if (probPct >= 35) return { label: 'STRONG WATCH', cls: 'bg-amber-500/20 text-amber-200 border-amber-500/50' }
  if (probPct >= 15) return { label: 'MODERATE', cls: 'bg-yellow-500/15 text-yellow-200 border-yellow-500/40' }
  return { label: 'LOW / NORMAL', cls: 'bg-emerald-500/15 text-emerald-200 border-emerald-500/40' }
}

const MiniMap: React.FC<{
  title: string
  subtitle: string
  grid: number[][]
  oceanMask: number[][]
  palette: 'depth' | 'mhw_prob' | 'anomaly'
  vmin: number
  vmax: number
  unit: string
}> = ({ title, subtitle, grid, oceanMask, palette, vmin, vmax, unit }) => {
  const ny = grid.length
  const nx = grid[0]?.length || 1
  return (
    <div className="bg-slate-950/75 border border-slate-800/80 rounded-xl p-3 flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs font-semibold text-white">{title}</div>
          <div className="text-[11px] text-slate-400">{subtitle}</div>
        </div>
        <span className="text-[10px] font-mono text-slate-400">
          {vmin}–{vmax} {unit}
        </span>
      </div>
      <div
        className="grid w-full aspect-square rounded-lg overflow-hidden border border-slate-800"
        style={{ gridTemplateColumns: `repeat(${nx}, minmax(0, 1fr))` }}
      >
        {Array.from({ length: ny }, (_, rowIdx) => {
          const iy = ny - 1 - rowIdx
          return Array.from({ length: nx }, (_, ix) => {
            const isOcean = oceanMask[iy][ix] === 1
            const val = grid[iy][ix]
            const bg = isOcean ? rgbString(valueToRgb(val, palette, vmin, vmax)) : '#1b2638'
            return (
              <div
                key={`${iy}-${ix}`}
                style={{ backgroundColor: bg }}
                title={isOcean ? `${val.toFixed(1)} ${unit}` : 'Land'}
              />
            )
          })
        })}
      </div>
      <div className="flex items-center gap-2 pt-0.5">
        <span className="text-[9px] font-mono text-slate-400">{vmin}</span>
        <div className="h-1.5 flex-1 rounded-full" style={{ background: cssGradient(palette) }} />
        <span className="text-[9px] font-mono text-slate-400">
          {vmax} {unit}
        </span>
      </div>
    </div>
  )
}

export const MarineHeatwaveMonitor: React.FC<MarineHeatwaveMonitorProps> = ({ data, basin }) => {
  const zones = data.mhw_summary.reef_zones
  const prim = data.mhw_summary.primary
  const truth = data.mhw_summary.truth
  const comp = data.mhw_summary.compare

  const idx50 = data.grid.depths_m.findIndex((d) => d >= 50)
  const idx100 = data.grid.depths_m.findIndex((d) => d >= 100)
  const prob50 = data.fields.mhw_prob_3d[Math.max(0, idx50)]
  const prob100 = data.fields.mhw_prob_3d[Math.max(0, idx100)]

  const zoneCards = [
    {
      name: 'Shallow Coral Reefs (0–30 m)',
      desc: 'Acropora & shallow lagoon reef bleaching zone',
      stats: zones.shallow_coral_0_30m,
      icon: Flame,
    },
    {
      name: 'Mesophotic Reefs (30–100 m)',
      desc: 'Hidden subsurface thermal refugia — invisible to satellites!',
      stats: zones.mesophotic_reef_30_100m,
      icon: ShieldAlert,
    },
    {
      name: 'Pelagic Fisheries (100–300 m)',
      desc: 'Thermocline habitat compression & tuna/squid foraging zone',
      stats: zones.pelagic_fishery_100_300m,
      icon: Waves,
    },
  ]

  return (
    <div className="flex flex-col gap-4">
      {/* Operational Banner */}
      <div className="glass-panel rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4 border-l-4 border-l-rose-500">
        <div>
          <div className="flex items-center gap-2 text-rose-300 text-xs font-semibold uppercase tracking-wider">
            <AlertTriangle className="w-4 h-4" />
            Southeast Asia Coral &amp; Fisheries Subsurface Marine Heatwave Monitor
          </div>
          <h2 className="text-lg font-bold text-white mt-1">
            {data.context.event_name} — {data.context.basin_name}
          </h2>
          <p className="text-xs text-slate-300 mt-1 max-w-2xl">
            Satellites only see the cloudy sea surface. PhyDA-Ocean reconstructs the full 3D warm-water volume and
            calibrated exceedance probabilities down to 1000 m so reef and fisheries managers know{' '}
            <span className="text-cyan-300 font-medium">how deep the heat goes</span> and{' '}
            <span className="text-amber-300 font-medium">how certain the alert is</span>.
          </p>
        </div>
        {basin && (
          <div className="bg-slate-950/75 border border-slate-800 rounded-xl px-4 py-3 text-xs">
            <div className="text-slate-400 flex items-center gap-1.5 mb-1">
              <Compass className="w-3.5 h-3.5 text-cyan-400" /> Monitored Reefs &amp; Shelves
            </div>
            <div className="flex flex-wrap gap-1.5">
              {basin.coral_regions.map((r) => (
                <span key={r} className="px-2 py-0.5 rounded-full bg-cyan-500/15 text-cyan-200 border border-cyan-500/30">
                  {r}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Ecological Depth Zone Risk Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {zoneCards.map((z) => {
          const badge = riskBadge(z.stats.high_risk_area_pct)
          const Icon = z.icon
          return (
            <div key={z.name} className="glass-panel rounded-2xl p-4 flex flex-col justify-between gap-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <Icon className="w-4 h-4 text-rose-400" />
                    <h3 className="text-sm font-semibold text-white">{z.name}</h3>
                  </div>
                  <p className="text-xs text-slate-400 mt-0.5">{z.desc}</p>
                </div>
              </div>
              <div className="flex items-center justify-between">
                <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${badge.cls}`}>
                  {badge.label}
                </span>
                <span className="text-xs font-mono text-rose-300">Peak +{z.stats.peak_warm_anom_c.toFixed(2)}°C</span>
              </div>
              <div className="grid grid-cols-2 gap-2 pt-2 border-t border-slate-800/80">
                <div>
                  <div className="text-[11px] text-slate-400">Basin Mean P(MHW)</div>
                  <div className="text-lg font-bold font-mono text-white">{z.stats.mean_mhw_prob_pct.toFixed(1)}%</div>
                </div>
                <div>
                  <div className="text-[11px] text-slate-400">Area w/ P ≥ 50%</div>
                  <div className="text-lg font-bold font-mono text-amber-300">{z.stats.high_risk_area_pct.toFixed(1)}%</div>
                </div>
              </div>
            </div>
          )
        })}
      </div>

      {/* 3D Volume & Depth Recovery Comparison Table */}
      <div className="glass-panel rounded-2xl p-4">
        <h3 className="text-sm font-semibold text-white mb-3">
          3D Marine Heatwave Volume &amp; Penetration Depth (Truth vs Assimilation)
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Product</th>
                <th className="py-2 px-3 text-right">Subsurface MHW Vol (km³)</th>
                <th className="py-2 px-3 text-right">Max MHW Depth (m)</th>
                <th className="py-2 px-3 text-right">Surface Area (%)</th>
                <th className="py-2 px-3 text-right">50 m Area (%)</th>
                <th className="py-2 px-3 text-right">100 m Area (%)</th>
                <th className="py-2 pl-3 text-right">Mean OHC Anom (MJ/m²)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              <tr className="text-white bg-slate-900/40">
                <td className="py-2.5 pr-3 font-sans font-semibold">Truth ({data.context.model_source.toUpperCase()})</td>
                <td className="py-2.5 px-3 text-right">{truth.subsurface_volume_km3.toLocaleString(undefined, { maximumFractionDigits: 1 })}</td>
                <td className="py-2.5 px-3 text-right">{truth.max_depth_m.toFixed(0)} m</td>
                <td className="py-2.5 px-3 text-right">{truth.surface_mhw_pct.toFixed(1)}%</td>
                <td className="py-2.5 px-3 text-right">{truth.mhw_50m_pct.toFixed(1)}%</td>
                <td className="py-2.5 px-3 text-right">{truth.mhw_100m_pct.toFixed(1)}%</td>
                <td className="py-2.5 pl-3 text-right">{truth.mean_ohc_anom_mj_m2.toFixed(1)}</td>
              </tr>
              <tr className="text-cyan-200 bg-cyan-950/25">
                <td className="py-2.5 pr-3 font-sans font-semibold">{data.metrics.primary.method_name}</td>
                <td className="py-2.5 px-3 text-right">{prim.subsurface_volume_km3.toLocaleString(undefined, { maximumFractionDigits: 1 })}</td>
                <td className="py-2.5 px-3 text-right">{prim.max_depth_m.toFixed(0)} m</td>
                <td className="py-2.5 px-3 text-right">{prim.surface_mhw_pct.toFixed(1)}%</td>
                <td className="py-2.5 px-3 text-right">{prim.mhw_50m_pct.toFixed(1)}%</td>
                <td className="py-2.5 px-3 text-right">{prim.mhw_100m_pct.toFixed(1)}%</td>
                <td className="py-2.5 pl-3 text-right">{prim.mean_ohc_anom_mj_m2.toFixed(1)}</td>
              </tr>
              <tr className="text-violet-200">
                <td className="py-2.5 pr-3 font-sans">{data.metrics.compare.method_name}</td>
                <td className="py-2.5 px-3 text-right">{comp.subsurface_volume_km3.toLocaleString(undefined, { maximumFractionDigits: 1 })}</td>
                <td className="py-2.5 px-3 text-right">{comp.max_depth_m.toFixed(0)} m</td>
                <td className="py-2.5 px-3 text-right">{comp.surface_mhw_pct.toFixed(1)}%</td>
                <td className="py-2.5 px-3 text-right">{comp.mhw_50m_pct.toFixed(1)}%</td>
                <td className="py-2.5 px-3 text-right">{comp.mhw_100m_pct.toFixed(1)}%</td>
                <td className="py-2.5 pl-3 text-right">{comp.mean_ohc_anom_mj_m2.toFixed(1)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* 4 Operational Subsurface Risk Maps */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
        <MiniMap
          title="Max Warm-Layer Depth (Truth)"
          subtitle="Deepest cell exceeding Hobday p90"
          grid={data.fields.mhw_max_depth_truth}
          oceanMask={data.grid.ocean_mask}
          palette="depth"
          vmin={0}
          vmax={250}
          unit="m"
        />
        <MiniMap
          title="Max Warm-Layer Depth (PhyDA)"
          subtitle="Reconstructed MHW vertical reach"
          grid={data.fields.mhw_max_depth_primary}
          oceanMask={data.grid.ocean_mask}
          palette="depth"
          vmin={0}
          vmax={250}
          unit="m"
        />
        <MiniMap
          title="P(Subsurface MHW) @ 50 m"
          subtitle="Mesophotic reef probabilistic alert"
          grid={prob50}
          oceanMask={data.grid.ocean_mask}
          palette="mhw_prob"
          vmin={0}
          vmax={1}
          unit="prob"
        />
        <MiniMap
          title="P(Subsurface MHW) @ 100 m"
          subtitle="Thermocline heatwave exceedance"
          grid={prob100}
          oceanMask={data.grid.ocean_mask}
          palette="mhw_prob"
          vmin={0}
          vmax={1}
          unit="prob"
        />
      </div>

      {/* Ethics & Disclaimer (Proposal Section 9) */}
      <div className="text-[11px] text-slate-400 bg-slate-950/60 border border-slate-800/70 rounded-xl px-4 py-2.5">
        <strong className="text-slate-300">Research Product Notice (Proposal Section 9):</strong> Outputs are experimental
        research reconstructions built on public datasets and OSSE simulations — not official national marine forecasts
        (which belong to operational agencies such as MetMalaysia and national oceanographic institutes).
      </div>
    </div>
  )
}
