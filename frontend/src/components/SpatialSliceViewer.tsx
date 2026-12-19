import React, { useEffect, useRef } from 'react'
import { Crosshair } from 'lucide-react'
import type { AssimilateResponse } from '../types'
import { rgbString, valueToRgb, type ColorPalette } from '../utils/colormaps'

interface HeatmapCanvasProps {
  title: string
  subtitle: string
  grid2d: number[][]
  oceanMask: number[][]
  palette: ColorPalette
  vmin: number
  vmax: number
  argoFloats: { iy: number; ix: number }[]
  cloudMask?: number[][]
  probeCell: { iy: number; ix: number }
  onSelectCell: (iy: number, ix: number) => void
  badge?: string
}

const HeatmapPanel: React.FC<HeatmapCanvasProps> = ({
  title,
  subtitle,
  grid2d,
  oceanMask,
  palette,
  vmin,
  vmax,
  argoFloats,
  cloudMask,
  probeCell,
  onSelectCell,
  badge,
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const ny = grid2d.length
  const nx = grid2d[0]?.length || 1

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const size = 216
    const dpr = window.devicePixelRatio || 1
    canvas.width = size * dpr
    canvas.height = size * dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const cw = size / nx
    const ch = size / ny

    for (let iy = 0; iy < ny; iy++) {
      // North up: canvas row 0 = ny - 1
      const drawY = (ny - 1 - iy) * ch
      for (let ix = 0; ix < nx; ix++) {
        const isOcean = oceanMask[iy][ix] === 1
        if (!isOcean) {
          ctx.fillStyle = '#1b2638'
        } else {
          const rgb = valueToRgb(grid2d[iy][ix], palette, vmin, vmax)
          ctx.fillStyle = rgbString(rgb)
        }
        ctx.fillRect(ix * cw, drawY, cw + 0.5, ch + 0.5)

        if (cloudMask && isOcean && cloudMask[iy][ix] === 1) {
          ctx.fillStyle = 'rgba(226, 232, 240, 0.42)'
          ctx.fillRect(ix * cw, drawY, cw + 0.5, ch + 0.5)
          ctx.strokeStyle = 'rgba(15, 23, 42, 0.35)'
          ctx.lineWidth = 0.6
          ctx.beginPath()
          ctx.moveTo(ix * cw, drawY)
          ctx.lineTo((ix + 1) * cw, drawY + ch)
          ctx.stroke()
        }
      }
    }

    // Draw Argo floats as crisp emerald diamonds
    for (const fl of argoFloats) {
      const fx = (fl.ix + 0.5) * cw
      const fy = (ny - 1 - fl.iy + 0.5) * ch
      ctx.beginPath()
      ctx.arc(fx, fy, 3.6, 0, Math.PI * 2)
      ctx.fillStyle = '#10b981'
      ctx.fill()
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 1.1
      ctx.stroke()
    }

    // Selected vertical profile probe crosshair
    const px = (probeCell.ix + 0.5) * cw
    const py = (ny - 1 - probeCell.iy + 0.5) * ch
    ctx.strokeStyle = '#38bdf8'
    ctx.lineWidth = 1.6
    ctx.beginPath()
    ctx.arc(px, py, 6.5, 0, Math.PI * 2)
    ctx.stroke()
    ctx.beginPath()
    ctx.moveTo(px - 10, py)
    ctx.lineTo(px + 10, py)
    ctx.moveTo(px, py - 10)
    ctx.lineTo(px, py + 10)
    ctx.stroke()
  }, [grid2d, oceanMask, palette, vmin, vmax, argoFloats, cloudMask, probeCell, ny, nx])

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const ix = Math.max(0, Math.min(nx - 1, Math.floor(((e.clientX - rect.left) / rect.width) * nx)))
    const canvasRow = Math.max(0, Math.min(ny - 1, Math.floor(((e.clientY - rect.top) / rect.height) * ny)))
    const iy = ny - 1 - canvasRow
    if (oceanMask[iy][ix] === 1) {
      onSelectCell(iy, ix)
    }
  }

  return (
    <div className="bg-slate-950/75 border border-slate-800/80 rounded-xl p-2.5 flex flex-col gap-1.5">
      <div className="flex items-start justify-between gap-1.5 min-h-[2.4rem]">
        <div className="min-w-0">
          <div className="text-xs font-semibold text-slate-100 leading-tight truncate" title={title}>
            {title}
          </div>
          <div className="text-[10px] text-slate-400 truncate">{subtitle}</div>
        </div>
        {badge && (
          <span className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-slate-800 text-cyan-300 border border-slate-700 whitespace-nowrap shrink-0">
            {badge}
          </span>
        )}
      </div>
      <canvas
        ref={ref}
        onClick={handleClick}
        className="w-full aspect-square rounded-lg cursor-crosshair border border-slate-800"
        title="Click any ocean pixel to inspect its 0–1000 m vertical temperature profile"
      />
    </div>
  )
}

interface SpatialSliceViewerProps {
  data: AssimilateResponse
  depthIdx: number
  sampleIndex: number
  probeCell: { iy: number; ix: number }
  onSelectCell: (iy: number, ix: number) => void
}

export const SpatialSliceViewer: React.FC<SpatialSliceViewerProps> = ({
  data,
  depthIdx,
  sampleIndex,
  probeCell,
  onSelectCell,
}) => {
  const depthM = data.grid.depths_m[depthIdx]
  const climSlice = data.fields.clim_mean_3d[depthIdx]

  const anomOf = (slice: number[][]) => slice.map((row, y) => row.map((v, x) => v - climSlice[y][x]))

  const truthAnom = anomOf(data.fields.truth_temp_3d[depthIdx])
  const compareAnom = anomOf(data.fields.compare_mean_3d[depthIdx])
  const safeSample = data.fields.primary_samples_3d[Math.min(sampleIndex, data.fields.primary_samples_3d.length - 1)]
  const primarySampleAnom = anomOf((safeSample ?? data.fields.primary_mean_3d)[depthIdx])
  const primaryStd = data.fields.primary_std_3d[depthIdx]

  return (
    <div className="glass-panel rounded-2xl p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Crosshair className="w-4 h-4 text-cyan-400" />
          <div>
            <h3 className="text-sm font-semibold text-white">
              Synchronized Horizontal Slice Comparison @ {depthM} m Depth
            </h3>
            <p className="text-xs text-slate-400">
              Click any ocean cell to probe its 0–1000 m vertical profile · Emerald dots = assimilated Argo floats
            </p>
          </div>
        </div>
        <div className="text-xs font-mono text-cyan-300 bg-cyan-950/50 border border-cyan-500/30 px-2.5 py-1 rounded-lg">
          Probe: {data.grid.lats[probeCell.iy].toFixed(2)}°N, {data.grid.lons[probeCell.ix].toFixed(2)}°E ·{' '}
          {data.observations.dist_to_argo_km[probeCell.iy][probeCell.ix].toFixed(0)} km to Argo
        </div>
      </div>

      <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
        <HeatmapPanel
          title="Truth Anomaly"
          subtitle={`${data.context.model_source.toUpperCase()} (${depthM} m)`}
          grid2d={truthAnom}
          oceanMask={data.grid.ocean_mask}
          palette="anomaly"
          vmin={-2.5}
          vmax={2.5}
          argoFloats={data.observations.argo_floats}
          cloudMask={depthIdx === 0 ? data.observations.cloud_mask : undefined}
          probeCell={probeCell}
          onSelectCell={onSelectCell}
          badge={depthIdx === 0 ? 'Clouds shown' : 'Subsurface'}
        />
        <HeatmapPanel
          title={`${data.metrics.compare.method_name}`}
          subtitle="Blurred regression mean"
          grid2d={compareAnom}
          oceanMask={data.grid.ocean_mask}
          palette="anomaly"
          vmin={-2.5}
          vmax={2.5}
          argoFloats={data.observations.argo_floats}
          probeCell={probeCell}
          onSelectCell={onSelectCell}
          badge={`Spec ${data.metrics.compare.spectral_ratio_sub100km.toFixed(2)}`}
        />
        <HeatmapPanel
          title={`${data.metrics.primary.method_name}`}
          subtitle={`Realization #${sampleIndex + 1} (sharp eddies)`}
          grid2d={primarySampleAnom}
          oceanMask={data.grid.ocean_mask}
          palette="anomaly"
          vmin={-2.5}
          vmax={2.5}
          argoFloats={data.observations.argo_floats}
          probeCell={probeCell}
          onSelectCell={onSelectCell}
          badge={`Spec ${data.metrics.primary.spectral_ratio_sub100km.toFixed(2)}`}
        />
        <HeatmapPanel
          title="Posterior Uncertainty (σ)"
          subtitle="Widens away from Argo & clouds"
          grid2d={primaryStd}
          oceanMask={data.grid.ocean_mask}
          palette="uncertainty"
          vmin={0.0}
          vmax={1.1}
          argoFloats={data.observations.argo_floats}
          probeCell={probeCell}
          onSelectCell={onSelectCell}
          badge={`Cov ${data.metrics.primary.coverage_90_pct.toFixed(0)}%`}
        />
      </div>
    </div>
  )
}
