import React, { useEffect, useRef, useState } from 'react'
import { Eye, Layers, Pause, Play, RotateCcw } from 'lucide-react'
import type { AssimilateResponse } from '../types'
import { cssGradient, rgbString, valueToRgb, type ColorPalette } from '../utils/colormaps'

export type CubeViewMode =
  | 'truth_anom'
  | 'compare_anom'
  | 'primary_mean_anom'
  | 'primary_sample_anom'
  | 'uncertainty'
  | 'mhw_prob'
  | 'temperature'

interface OceanCutaway3DProps {
  data: AssimilateResponse
  viewMode: CubeViewMode
  onChangeViewMode: (m: CubeViewMode) => void
  sampleIndex: number
  onChangeSampleIndex: (idx: number) => void
  depthIdx: number
  cutLatIdx: number
  cutLonIdx: number
  onChangeDepthIdx: (idx: number) => void
  onChangeCutLatIdx: (idx: number) => void
  onChangeCutLonIdx: (idx: number) => void
  showClouds: boolean
  showArgoPins: boolean
  showMhwOutline: boolean
  onToggleClouds: () => void
  onToggleArgoPins: () => void
  onToggleMhwOutline: () => void
}

interface Vec3 {
  x: number
  y: number
  z: number
}

function projectPoint(
  p: Vec3,
  yaw: number,
  pitch: number,
  cx: number,
  cy: number,
  scale: number
): { sx: number; sy: number; depth: number } {
  const cyaw = Math.cos(yaw)
  const syaw = Math.sin(yaw)
  const cpitch = Math.cos(pitch)
  const spitch = Math.sin(pitch)

  const x1 = p.x * cyaw - p.y * syaw
  const y1 = p.x * syaw + p.y * cyaw
  const z1 = p.z

  const y2 = y1 * cpitch - z1 * spitch
  const z2 = y1 * spitch + z1 * cpitch

  const persp = 4.6 / (4.6 - y2 * 0.55)
  return {
    sx: cx + x1 * scale * persp,
    sy: cy - z2 * scale * persp,
    depth: y2,
  }
}

export const OceanCutaway3D: React.FC<OceanCutaway3DProps> = ({
  data,
  viewMode,
  onChangeViewMode,
  sampleIndex,
  onChangeSampleIndex,
  depthIdx,
  cutLatIdx,
  cutLonIdx,
  onChangeDepthIdx,
  onChangeCutLatIdx,
  onChangeCutLonIdx,
  showClouds,
  showArgoPins,
  showMhwOutline,
  onToggleClouds,
  onToggleArgoPins,
  onToggleMhwOutline,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [yaw, setYaw] = useState(-0.62)
  const [pitch, setPitch] = useState(0.46)
  const [playingSamples, setPlayingSamples] = useState(false)
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 })

  const nSamples = data.fields.primary_samples_3d.length
  const safeSampleIdx = Math.min(sampleIndex, Math.max(0, nSamples - 1))

  useEffect(() => {
    if (!playingSamples || nSamples <= 1) return
    const timer = window.setInterval(() => {
      onChangeSampleIndex((safeSampleIdx + 1) % nSamples)
    }, 850)
    return () => window.clearInterval(timer)
  }, [playingSamples, safeSampleIdx, nSamples, onChangeSampleIndex])

  // Select 3D scalar field and palette
  const getFieldAndScale = (): {
    field: number[][][]
    palette: ColorPalette
    vmin: number
    vmax: number
    unit: string
    label: string
  } => {
    const clim = data.fields.clim_mean_3d
    const subClim = (arr: number[][][]) =>
      arr.map((plane, k) => plane.map((row, y) => row.map((v, x) => v - clim[k][y][x])))

    switch (viewMode) {
      case 'truth_anom':
        return {
          field: subClim(data.fields.truth_temp_3d),
          palette: 'anomaly',
          vmin: -2.6,
          vmax: 2.6,
          unit: '°C anom',
          label: `Truth (${data.context.model_source.toUpperCase()}) Anomaly`,
        }
      case 'compare_anom':
        return {
          field: subClim(data.fields.compare_mean_3d),
          palette: 'anomaly',
          vmin: -2.6,
          vmax: 2.6,
          unit: '°C anom',
          label: `${data.metrics.compare.method_name} Anomaly`,
        }
      case 'primary_mean_anom':
        return {
          field: subClim(data.fields.primary_mean_3d),
          palette: 'anomaly',
          vmin: -2.6,
          vmax: 2.6,
          unit: '°C anom',
          label: `${data.metrics.primary.method_name} Mean Anomaly`,
        }
      case 'primary_sample_anom':
        return {
          field: subClim(data.fields.primary_samples_3d[safeSampleIdx] ?? data.fields.primary_mean_3d),
          palette: 'anomaly',
          vmin: -2.6,
          vmax: 2.6,
          unit: '°C anom',
          label: `${data.metrics.primary.method_name} Sample #${safeSampleIdx + 1}`,
        }
      case 'uncertainty':
        return {
          field: data.fields.primary_std_3d,
          palette: 'uncertainty',
          vmin: 0.0,
          vmax: 1.15,
          unit: '°C σ',
          label: `${data.metrics.primary.method_name} Posterior Uncertainty (σ)`,
        }
      case 'mhw_prob':
        return {
          field: data.fields.mhw_prob_3d,
          palette: 'mhw_prob',
          vmin: 0.0,
          vmax: 1.0,
          unit: 'P(MHW)',
          label: 'Subsurface MHW Exceedance Prob P(T > T_p90)',
        }
      case 'temperature':
        return {
          field: data.fields.primary_mean_3d,
          palette: 'temperature',
          vmin: 5.0,
          vmax: 32.0,
          unit: '°C',
          label: `${data.metrics.primary.method_name} Absolute Temp (°C)`,
        }
    }
  }

  const meta = getFieldAndScale()

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = window.devicePixelRatio || 1
    const rect = canvas.getBoundingClientRect()
    const width = Math.max(320, Math.floor(rect.width))
    const height = Math.max(300, Math.floor(rect.height))
    canvas.width = width * dpr
    canvas.height = height * dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    // Deep ocean background radial glow
    const bgGrad = ctx.createRadialGradient(width * 0.5, height * 0.45, 20, width * 0.5, height * 0.5, width * 0.65)
    bgGrad.addColorStop(0, '#0c1f3d')
    bgGrad.addColorStop(1, '#040a16')
    ctx.fillStyle = bgGrad
    ctx.fillRect(0, 0, width, height)

    const { field, palette, vmin, vmax } = meta
    const nz = data.grid.depths_m.length
    const ny = data.grid.lats.length
    const nx = data.grid.lons.length
    const oceanMask = data.grid.ocean_mask
    const cloudMask = data.observations.cloud_mask
    const mhwProb = data.fields.mhw_prob_3d

    const cx = width * 0.5
    const cy = height * 0.52
    const scale = Math.min(width, height) * 0.325

    // Cube coordinate mapping:
    // x in [-1, 1] (Lon west->east), y in [-1, 1] (Lat south->north), z in [-0.72, 0.72] (depth 1000m->0m)
    const xOf = (ix: number) => -1.0 + (2.0 * ix) / nx
    const yOf = (iy: number) => -1.0 + (2.0 * iy) / ny
    // Non-linear visual depth stretch so upper 300 m (where MHWs live!) gets generous 60% vertical space
    const zNorm = (k: number) => {
      const frac = Math.pow(data.grid.depths_m[Math.min(k, nz - 1)] / 1000.0, 0.55)
      return 0.72 - 1.44 * frac
    }
    const zOfLevelEdge = (k: number) => {
      if (k <= 0) return 0.72
      if (k >= nz) return -0.72
      return 0.5 * (zNorm(k - 1) + zNorm(k))
    }

    const activeTopZ = zOfLevelEdge(depthIdx)
    const maxLat = Math.max(2, Math.min(ny, cutLatIdx + 1))
    const maxLon = Math.max(2, Math.min(nx, cutLonIdx + 1))

    interface Quad {
      pts: { sx: number; sy: number }[]
      depth: number
      fill: string
      stroke?: string
      strokeWidth?: number
    }

    const quads: Quad[] = []

    const pushQuad = (p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, fill: string, stroke?: string, strokeWidth = 0.4) => {
      const q0 = projectPoint(p0, yaw, pitch, cx, cy, scale)
      const q1 = projectPoint(p1, yaw, pitch, cx, cy, scale)
      const q2 = projectPoint(p2, yaw, pitch, cx, cy, scale)
      const q3 = projectPoint(p3, yaw, pitch, cx, cy, scale)
      quads.push({
        pts: [q0, q1, q2, q3],
        depth: 0.25 * (q0.depth + q1.depth + q2.depth + q3.depth),
        fill,
        stroke,
        strokeWidth,
      })
    }

    // 1. Horizontal Top Cut Plane at depthIdx (x in [0..maxLon], y in [0..maxLat])
    for (let iy = 0; iy < maxLat; iy++) {
      for (let ix = 0; ix < maxLon; ix++) {
        const isOcean = oceanMask[iy][ix] === 1
        let fill: string
        if (!isOcean) {
          fill = '#1c2838'
        } else {
          const val = field[depthIdx][iy][ix]
          const rgb = valueToRgb(val, palette, vmin, vmax)
          fill = rgbString(rgb)
        }
        const isMhwCell = showMhwOutline && isOcean && mhwProb[depthIdx][iy][ix] >= 0.55
        pushQuad(
          { x: xOf(ix), y: yOf(iy), z: activeTopZ },
          { x: xOf(ix + 1), y: yOf(iy), z: activeTopZ },
          { x: xOf(ix + 1), y: yOf(iy + 1), z: activeTopZ },
          { x: xOf(ix), y: yOf(iy + 1), z: activeTopZ },
          fill,
          isMhwCell ? 'rgba(255, 245, 157, 0.78)' : 'rgba(15, 23, 42, 0.12)',
          isMhwCell ? 1.15 : 0.35
        )
        // Optional cloud mask overlay when looking near surface (depthIdx <= 1)
        if (showClouds && depthIdx <= 1 && isOcean && cloudMask[iy][ix] === 1) {
          pushQuad(
            { x: xOf(ix), y: yOf(iy), z: activeTopZ + 0.025 },
            { x: xOf(ix + 1), y: yOf(iy), z: activeTopZ + 0.025 },
            { x: xOf(ix + 1), y: yOf(iy + 1), z: activeTopZ + 0.025 },
            { x: xOf(ix), y: yOf(iy + 1), z: activeTopZ + 0.025 },
            'rgba(226, 232, 240, 0.34)',
            'rgba(248, 250, 252, 0.25)',
            0.35
          )
        }
      }
    }

    // 2. Zonal Vertical Cut-Away Wall (Front face at iy = 0 OR iy = maxLat-1 depending on yaw)
    const frontYIdx = Math.cos(yaw) >= 0 ? 0 : maxLat - 1
    const frontYCoord = frontYIdx === 0 ? yOf(0) : yOf(maxLat)
    for (let k = depthIdx; k < nz; k++) {
      const zTop = zOfLevelEdge(k)
      const zBot = zOfLevelEdge(k + 1)
      for (let ix = 0; ix < maxLon; ix++) {
        const isOcean = oceanMask[frontYIdx][ix] === 1
        const rgb = isOcean ? valueToRgb(field[k][frontYIdx][ix], palette, vmin, vmax) : ([24, 34, 48] as [number, number, number])
        // Subtle vertical face shading for 3D depth perception
        const shaded: [number, number, number] = [
          Math.round(rgb[0] * 0.88),
          Math.round(rgb[1] * 0.90),
          Math.round(rgb[2] * 0.94),
        ]
        const isMhwCell = showMhwOutline && isOcean && mhwProb[k][frontYIdx][ix] >= 0.55
        pushQuad(
          { x: xOf(ix), y: frontYCoord, z: zTop },
          { x: xOf(ix + 1), y: frontYCoord, z: zTop },
          { x: xOf(ix + 1), y: frontYCoord, z: zBot },
          { x: xOf(ix), y: frontYCoord, z: zBot },
          rgbString(shaded),
          isMhwCell ? 'rgba(255, 238, 120, 0.85)' : 'rgba(2, 6, 23, 0.16)',
          isMhwCell ? 1.1 : 0.35
        )
      }
    }

    // 3. Meridional Vertical Cut-Away Wall (Side face at ix = maxLon-1 or ix = 0 depending on yaw)
    const sideXIdx = Math.sin(yaw) <= 0 ? maxLon - 1 : 0
    const sideXCoord = sideXIdx === 0 ? xOf(0) : xOf(maxLon)
    for (let k = depthIdx; k < nz; k++) {
      const zTop = zOfLevelEdge(k)
      const zBot = zOfLevelEdge(k + 1)
      for (let iy = 0; iy < maxLat; iy++) {
        const isOcean = oceanMask[iy][sideXIdx] === 1
        const rgb = isOcean ? valueToRgb(field[k][iy][sideXIdx], palette, vmin, vmax) : ([20, 30, 44] as [number, number, number])
        const shaded: [number, number, number] = [
          Math.round(rgb[0] * 0.78),
          Math.round(rgb[1] * 0.82),
          Math.round(rgb[2] * 0.88),
        ]
        const isMhwCell = showMhwOutline && isOcean && mhwProb[k][iy][sideXIdx] >= 0.55
        pushQuad(
          { x: sideXCoord, y: yOf(iy), z: zTop },
          { x: sideXCoord, y: yOf(iy + 1), z: zTop },
          { x: sideXCoord, y: yOf(iy + 1), z: zBot },
          { x: sideXCoord, y: yOf(iy), z: zBot },
          rgbString(shaded),
          isMhwCell ? 'rgba(255, 238, 120, 0.85)' : 'rgba(2, 6, 23, 0.16)',
          isMhwCell ? 1.1 : 0.35
        )
      }
    }

    // Painter's algorithm sort (back to front)
    quads.sort((a, b) => a.depth - b.depth)
    for (const q of quads) {
      ctx.beginPath()
      ctx.moveTo(q.pts[0].sx, q.pts[0].sy)
      ctx.lineTo(q.pts[1].sx, q.pts[1].sy)
      ctx.lineTo(q.pts[2].sx, q.pts[2].sy)
      ctx.lineTo(q.pts[3].sx, q.pts[3].sy)
      ctx.closePath()
      ctx.fillStyle = q.fill
      ctx.fill()
      if (q.stroke) {
        ctx.strokeStyle = q.stroke
        ctx.lineWidth = q.strokeWidth || 0.4
        ctx.stroke()
      }
    }

    // Draw outer full-domain wireframe cage so cut-away volume feels spatial
    const corners: Vec3[] = [
      { x: -1, y: -1, z: 0.72 },
      { x: 1, y: -1, z: 0.72 },
      { x: 1, y: 1, z: 0.72 },
      { x: -1, y: 1, z: 0.72 },
      { x: -1, y: -1, z: -0.72 },
      { x: 1, y: -1, z: -0.72 },
      { x: 1, y: 1, z: -0.72 },
      { x: -1, y: 1, z: -0.72 },
    ]
    const pc = corners.map((c) => projectPoint(c, yaw, pitch, cx, cy, scale))
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.28)'
    ctx.lineWidth = 1.0
    for (const [a, b] of edges) {
      ctx.beginPath()
      ctx.moveTo(pc[a].sx, pc[a].sy)
      ctx.lineTo(pc[b].sx, pc[b].sy)
      ctx.stroke()
    }

    // Draw vertical Argo float pins (0m -> 1000m) + glowing surface buoy marker
    if (showArgoPins) {
      for (const fl of data.observations.argo_floats) {
        if (fl.iy >= maxLat || fl.ix >= maxLon) continue
        const fx = xOf(fl.ix + 0.5)
        const fy = yOf(fl.iy + 0.5)
        const pTop = projectPoint({ x: fx, y: fy, z: activeTopZ + 0.08 }, yaw, pitch, cx, cy, scale)
        const pSurf = projectPoint({ x: fx, y: fy, z: activeTopZ }, yaw, pitch, cx, cy, scale)
        const pBot = projectPoint({ x: fx, y: fy, z: -0.70 }, yaw, pitch, cx, cy, scale)

        // Subsurface dashed profile line
        ctx.save()
        ctx.setLineDash([3, 3])
        ctx.strokeStyle = 'rgba(52, 211, 153, 0.65)'
        ctx.lineWidth = 1.3
        ctx.beginPath()
        ctx.moveTo(pSurf.sx, pSurf.sy)
        ctx.lineTo(pBot.sx, pBot.sy)
        ctx.stroke()
        ctx.restore()

        // Stem above surface
        ctx.strokeStyle = '#34d399'
        ctx.lineWidth = 1.8
        ctx.beginPath()
        ctx.moveTo(pSurf.sx, pSurf.sy)
        ctx.lineTo(pTop.sx, pTop.sy)
        ctx.stroke()

        // Glowing float head
        ctx.beginPath()
        ctx.arc(pTop.sx, pTop.sy, 4.2, 0, Math.PI * 2)
        ctx.fillStyle = '#10b981'
        ctx.fill()
        ctx.strokeStyle = '#ecfdf5'
        ctx.lineWidth = 1.2
        ctx.stroke()
      }
    }

    // Axis annotations (Depth ticks + Lat/Lon corners)
    ctx.fillStyle = 'rgba(186, 230, 253, 0.85)'
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace'
    const depthLabels = [0, 50, 150, 500, 1000]
    for (const dm of depthLabels) {
      const kIdx = data.grid.depths_m.findIndex((d) => d >= dm)
      if (kIdx < 0) continue
      const pTick = projectPoint({ x: -1.08, y: -1.04, z: zNorm(kIdx) }, yaw, pitch, cx, cy, scale)
      ctx.fillText(`${dm}m`, pTick.sx - 28, pTick.sy + 3)
    }

    const pLonStart = projectPoint({ x: -0.92, y: -1.14, z: -0.78 }, yaw, pitch, cx, cy, scale)
    const pLonEnd = projectPoint({ x: 0.88, y: -1.14, z: -0.78 }, yaw, pitch, cx, cy, scale)
    ctx.fillText(`${data.grid.lons[0].toFixed(1)}°E`, Math.max(8, pLonStart.sx - 12), Math.min(height - 10, pLonStart.sy))
    ctx.fillText(`${data.grid.lons[nx - 1].toFixed(1)}°E`, Math.min(width - 48, pLonEnd.sx - 18), Math.min(height - 10, pLonEnd.sy))

    const pLatEnd = projectPoint({ x: 1.06, y: 0.90, z: -0.78 }, yaw, pitch, cx, cy, scale)
    ctx.fillText(`${data.grid.lats[ny - 1].toFixed(1)}°N`, Math.min(width - 48, pLatEnd.sx), Math.min(height - 10, pLatEnd.sy))
  }, [data, viewMode, safeSampleIdx, depthIdx, cutLatIdx, cutLonIdx, yaw, pitch, showClouds, showArgoPins, showMhwOutline, meta])

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    dragRef.current = { active: true, x: e.clientX, y: e.clientY }
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active) return
    const dx = e.clientX - dragRef.current.x
    const dy = e.clientY - dragRef.current.y
    dragRef.current.x = e.clientX
    dragRef.current.y = e.clientY
    setYaw((prev) => prev + dx * 0.008)
    setPitch((prev) => Math.max(0.08, Math.min(1.25, prev + dy * 0.006)))
  }

  const handlePointerUp = () => {
    dragRef.current.active = false
  }

  const viewOptions: { id: CubeViewMode; label: string }[] = [
    { id: 'primary_mean_anom', label: 'PhyDA Mean' },
    { id: 'primary_sample_anom', label: `Sample #${safeSampleIdx + 1}` },
    { id: 'truth_anom', label: 'Truth' },
    { id: 'compare_anom', label: data.metrics.compare.method_name.split(' ')[0] },
    { id: 'uncertainty', label: 'Uncertainty σ' },
    { id: 'mhw_prob', label: 'MHW Prob' },
    { id: 'temperature', label: 'Temp (°C)' },
  ]

  return (
    <div className="glass-panel rounded-2xl p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-white tracking-tight">
              3D Ocean Cut-Away Volume — {data.context.basin_name}
            </h2>
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            {meta.label} · Drag cube to rotate · Slice depth/lat/lon to reveal hidden subsurface heatwaves
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {viewOptions.map((opt) => (
            <button
              key={opt.id}
              onClick={() => onChangeViewMode(opt.id)}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium whitespace-nowrap transition cursor-pointer ${
                viewMode === opt.id
                  ? 'bg-cyan-500/25 text-cyan-200 border border-cyan-400/50'
                  : 'bg-slate-900/70 text-slate-400 border border-slate-700/60 hover:text-slate-200'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Canvas Container */}
      <div className="relative rounded-xl overflow-hidden border border-slate-800/90 bg-[#040a16]">
        <canvas
          ref={canvasRef}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="w-full h-[380px] cursor-grab active:cursor-grabbing block"
        />

        {/* Top-left overlay toggles */}
        <div className="absolute top-3 left-3 flex flex-wrap gap-1.5">
          <button
            onClick={onToggleArgoPins}
            className={`px-2 py-1 rounded-md text-[11px] font-medium backdrop-blur-md border transition cursor-pointer ${
              showArgoPins
                ? 'bg-emerald-500/20 text-emerald-200 border-emerald-400/40'
                : 'bg-slate-900/75 text-slate-400 border-slate-700/60'
            }`}
          >
            Argo Floats ({data.observations.argo_floats.length})
          </button>
          <button
            onClick={onToggleClouds}
            className={`px-2 py-1 rounded-md text-[11px] font-medium backdrop-blur-md border transition cursor-pointer ${
              showClouds
                ? 'bg-slate-200/20 text-slate-100 border-slate-300/40'
                : 'bg-slate-900/75 text-slate-400 border-slate-700/60'
            }`}
          >
            Cloud Mask ({Math.round(data.context.cloud_fraction_actual * 100)}%)
          </button>
          <button
            onClick={onToggleMhwOutline}
            className={`px-2 py-1 rounded-md text-[11px] font-medium backdrop-blur-md border transition cursor-pointer ${
              showMhwOutline
                ? 'bg-amber-500/25 text-amber-200 border-amber-400/50'
                : 'bg-slate-900/75 text-slate-400 border-slate-700/60'
            }`}
          >
            MHW Core Contour
          </button>
        </div>

        {/* Top-right reset view & sample player */}
        <div className="absolute top-3 right-3 flex items-center gap-1.5">
          {nSamples > 1 && (
            <button
              onClick={() => {
                onChangeViewMode('primary_sample_anom')
                setPlayingSamples((p) => !p)
              }}
              className="flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium bg-cyan-500/20 text-cyan-200 border border-cyan-400/40 hover:bg-cyan-500/30 backdrop-blur-md cursor-pointer"
              title="Animate individual posterior diffusion samples"
            >
              {playingSamples ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
              {playingSamples ? 'Pause Samples' : 'Flip Samples'}
            </button>
          )}
          <button
            onClick={() => {
              setYaw(-0.62)
              setPitch(0.46)
            }}
            className="p-1.5 rounded-md bg-slate-900/80 text-slate-300 border border-slate-700/70 hover:text-white cursor-pointer"
            title="Reset 3D camera"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Bottom-left Colorbar */}
        <div className="absolute bottom-2.5 left-2.5 bg-slate-950/85 backdrop-blur-md border border-slate-800 rounded-lg px-2 py-1 w-44">
          <div className="flex justify-between text-[10px] text-slate-300 font-mono mb-1">
            <span>{meta.vmin.toFixed(1)}</span>
            <span className="text-slate-400">{meta.unit}</span>
            <span>{meta.vmax.toFixed(1)}</span>
          </div>
          <div className="h-2 rounded-full w-full" style={{ background: cssGradient(meta.palette) }} />
        </div>

        {/* Bottom-right Sample Picker when in sample mode */}
        {viewMode === 'primary_sample_anom' && nSamples > 1 && (
          <div className="absolute bottom-3 right-3 bg-slate-950/85 backdrop-blur-md border border-slate-800 rounded-lg px-2.5 py-1.5 flex items-center gap-1.5">
            <Eye className="w-3 h-3 text-cyan-400" />
            <span className="text-[11px] text-slate-300">Sample:</span>
            {Array.from({ length: nSamples }, (_, idx) => (
              <button
                key={idx}
                onClick={() => onChangeSampleIndex(idx)}
                className={`w-5 h-5 rounded text-[11px] font-mono cursor-pointer ${
                  safeSampleIdx === idx
                    ? 'bg-cyan-500 text-slate-950 font-bold'
                    : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                }`}
              >
                {idx + 1}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Interactive Cut-Away Sliders */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 bg-slate-950/60 border border-slate-800/70 rounded-xl p-3">
        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-slate-400">Horizontal Depth Peel</span>
            <span className="font-mono text-cyan-300 font-semibold">{data.grid.depths_m[depthIdx]} m</span>
          </div>
          <input
            type="range"
            min={0}
            max={data.grid.depths_m.length - 1}
            value={depthIdx}
            onChange={(e) => onChangeDepthIdx(Number(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer"
          />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-slate-400">Latitude Cut-Away (N)</span>
            <span className="font-mono text-cyan-300 font-semibold">{data.grid.lats[cutLatIdx]?.toFixed(2)}°N</span>
          </div>
          <input
            type="range"
            min={4}
            max={data.grid.lats.length - 1}
            value={cutLatIdx}
            onChange={(e) => onChangeCutLatIdx(Number(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer"
          />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-slate-400">Longitude Cut-Away (E)</span>
            <span className="font-mono text-cyan-300 font-semibold">{data.grid.lons[cutLonIdx]?.toFixed(2)}°E</span>
          </div>
          <input
            type="range"
            min={4}
            max={data.grid.lons.length - 1}
            value={cutLonIdx}
            onChange={(e) => onChangeCutLonIdx(Number(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer"
          />
        </div>
      </div>
    </div>
  )
}
