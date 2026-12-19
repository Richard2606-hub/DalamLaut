import { useCallback, useEffect, useState } from 'react'
import {
  BookOpen,
  CloudRain,
  Flame,
  FlaskConical,
  Layers,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Waves,
} from 'lucide-react'
import { api } from './api'
import { MarineHeatwaveMonitor } from './components/MarineHeatwaveMonitor'
import { OceanCutaway3D, type CubeViewMode } from './components/OceanCutaway3D'
import { PhyDAArchitectureView } from './components/PhyDAArchitectureView'
import { ResearchBenchmarks } from './components/ResearchBenchmarks'
import { SpatialSliceViewer } from './components/SpatialSliceViewer'
import { UncertaintyDiagnostics } from './components/UncertaintyDiagnostics'
import { VerticalProfileChart } from './components/VerticalProfileChart'
import type { AssimilateParams, AssimilateResponse, ExperimentsSuite, MetadataResponse } from './types'

type MainTab = 'studio' | 'mhw' | 'benchmarks' | 'architecture'

const DEFAULT_PARAMS: AssimilateParams = {
  basin_id: 'south_china_sea',
  event_id: 'scs_2020_mhw',
  model_source: 'glorys12v1',
  method_id: 'phyda_ocean',
  compare_method_id: 'unet',
  argo_sparsity_pct: 100,
  cloud_fraction: 0.6,
  n_samples: 16,
  n_steps: 10,
  guidance_scale: 1.0,
  use_latent_space: true,
  use_static_stability: true,
  use_steric_ssh: true,
  use_vertical_smoothness: true,
  use_learned_obs_error: true,
  use_temporal_window: true,
  use_conformal_calibration: true,
  seed: 101,
}

export function App() {
  const [activeTab, setActiveTab] = useState<MainTab>('studio')
  const [metadata, setMetadata] = useState<MetadataResponse | null>(null)
  const [params, setParams] = useState<AssimilateParams>(DEFAULT_PARAMS)
  const [assimData, setAssimData] = useState<AssimilateResponse | null>(null)
  const [assimLoading, setAssimLoading] = useState(false)
  const [assimError, setAssimError] = useState<string | null>(null)

  const [suite, setSuite] = useState<ExperimentsSuite | null>(null)
  const [suiteLoading, setSuiteLoading] = useState(false)

  // Interactive 3D & slice viewer states
  const [cubeViewMode, setCubeViewMode] = useState<CubeViewMode>('primary_sample_anom')
  const [sampleIndex, setSampleIndex] = useState(0)
  const [depthIdx, setDepthIdx] = useState(5) // 50 m subsurface default!
  const [cutLatIdx, setCutLatIdx] = useState(23)
  const [cutLonIdx, setCutLonIdx] = useState(23)
  const [showClouds, setShowClouds] = useState(true)
  const [showArgoPins, setShowArgoPins] = useState(true)
  const [showMhwOutline, setShowMhwOutline] = useState(true)
  const [probeCell, setProbeCell] = useState<{ iy: number; ix: number }>({ iy: 12, ix: 12 })

  const runAssimilation = useCallback(async (nextParams: AssimilateParams) => {
    setAssimLoading(true)
    setAssimError(null)
    try {
      const res = await api.assimilate(nextParams)
      setAssimData(res)
      // Pick an ocean cell near the MHW center for initial probe if current cell is land
      if (res.grid.ocean_mask[12]?.[12] === 0) {
        for (let iy = 8; iy < 18; iy++) {
          for (let ix = 8; ix < 18; ix++) {
            if (res.grid.ocean_mask[iy][ix] === 1) {
              setProbeCell({ iy, ix })
              return
            }
          }
        }
      }
    } catch (err) {
      setAssimError(err instanceof Error ? err.message : 'Failed to run ocean assimilation')
    } finally {
      setAssimLoading(false)
    }
  }, [])

  const loadSuite = useCallback(async (forceRerun = false) => {
    setSuiteLoading(true)
    try {
      const res = await api.getExperimentsSuite(forceRerun)
      setSuite(res)
    } catch (err) {
      console.error('Failed to load benchmark suite:', err)
    } finally {
      setSuiteLoading(false)
    }
  }, [])

  useEffect(() => {
    api
      .getMetadata()
      .then((m) => {
        setMetadata(m)
      })
      .catch((e) => setAssimError(e.message))
    runAssimilation(DEFAULT_PARAMS)
  }, [runAssimilation])

  // Lazy-load full E1-E7 suite when user opens Benchmarks tab (or pre-warm right after first render)
  useEffect(() => {
    if (activeTab === 'benchmarks' && !suite && !suiteLoading) {
      loadSuite(false)
    }
  }, [activeTab, suite, suiteLoading, loadSuite])

  const updateParam = <K extends keyof AssimilateParams>(key: K, val: AssimilateParams[K]) => {
    setParams((prev) => ({ ...prev, [key]: val }))
  }

  const currentBasin = metadata?.basins.find((b) => b.id === params.basin_id)
  const pMet = assimData?.metrics.primary
  const cMet = assimData?.metrics.compare

  return (
    <div className="min-h-screen flex flex-col bg-[#050d1a] text-slate-100">
      {/* Top Navigation Header */}
      <header className="sticky top-0 z-30 border-b border-cyan-500/15 bg-[#050d1a]/90 backdrop-blur-xl">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/25">
              <Waves className="w-5 h-5 text-slate-950" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">DalamLaut</h1>
                <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                  PhyDA-Ocean v1.0
                </span>
              </div>
              <p className="text-[11px] text-slate-400 hidden sm:block">
                Physics-Guided Latent Diffusion 3D Ocean Assimilation · Southeast Asian Seas
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1 bg-slate-900/80 p-1 rounded-xl border border-slate-800">
            {[
              { id: 'studio', label: '3D Assimilation Studio', icon: Layers },
              { id: 'mhw', label: 'MHW Reef & Fisheries', icon: Flame },
              { id: 'benchmarks', label: 'Experiments E1–E7', icon: FlaskConical },
              { id: 'architecture', label: 'PhyDA-Ocean Method', icon: BookOpen },
            ].map((item) => {
              const Icon = item.icon
              const active = activeTab === item.id
              return (
                <button
                  key={item.id}
                  onClick={() => {
                    setActiveTab(item.id as MainTab)
                    window.scrollTo({ top: 0, behavior: 'smooth' })
                  }}
                  className={`flex items-center gap-1.5 px-2.5 lg:px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition cursor-pointer ${
                    active
                      ? 'bg-cyan-500 text-slate-950 font-semibold shadow-sm'
                      : 'text-slate-300 hover:text-white hover:bg-slate-800/70'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span className="hidden md:inline">{item.label}</span>
                  <span className="md:hidden">{item.label.split(' ')[0]}</span>
                </button>
              )
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 sm:px-6 py-5">
        {assimError && (
          <div className="mb-4 rounded-xl bg-rose-950/50 border border-rose-500/40 px-4 py-3 text-xs text-rose-200 flex items-center justify-between">
            <span>{assimError}</span>
            <button
              onClick={() => runAssimilation(params)}
              className="px-2.5 py-1 rounded bg-rose-500/20 border border-rose-400/40 hover:bg-rose-500/30 cursor-pointer"
            >
              Retry
            </button>
          </div>
        )}

        {/* ==================== TAB 1: LIVE 3D ASSIMILATION STUDIO ==================== */}
        {activeTab === 'studio' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            {/* Left Sidebar: Interactive OSSE & PhyDA-Ocean Controls */}
            <aside className="lg:col-span-3 flex flex-col gap-4">
              <div className="glass-panel rounded-2xl p-4 flex flex-col gap-3.5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Sliders className="w-4 h-4 text-cyan-400" />
                    <h2 className="text-sm font-semibold text-white">OSSE &amp; Model Controls</h2>
                  </div>
                  <button
                    onClick={() => runAssimilation(params)}
                    disabled={assimLoading}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500 text-slate-950 hover:bg-cyan-400 disabled:opacity-50 transition shadow-md shadow-cyan-500/20 cursor-pointer"
                  >
                    {assimLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                    Run
                  </button>
                </div>

                {/* Basin & Event */}
                <div className="space-y-2.5">
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">Southeast Asian Basin</label>
                    <select
                      value={params.basin_id}
                      onChange={(e) => updateParam('basin_id', e.target.value)}
                      className="w-full rounded-lg bg-slate-950 border border-slate-700/80 px-2.5 py-1.5 text-xs text-white focus:border-cyan-500 focus:outline-none"
                    >
                      {(metadata?.basins || []).map((b) => (
                        <option key={b.id} value={b.id}>
                          {b.name} ({b.split_role.toUpperCase()})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">Marine Heatwave Scenario</label>
                    <select
                      value={params.event_id}
                      onChange={(e) => updateParam('event_id', e.target.value)}
                      className="w-full rounded-lg bg-slate-950 border border-slate-700/80 px-2.5 py-1.5 text-xs text-white focus:border-cyan-500 focus:outline-none"
                    >
                      {(metadata?.events || []).map((ev) => (
                        <option key={ev.id} value={ev.id}>
                          {ev.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">Truth Ocean Product (RQ5 Transfer)</label>
                    <div className="grid grid-cols-2 gap-1.5">
                      {[
                        { id: 'glorys12v1', label: 'GLORYS12V1' },
                        { id: 'hycom_oras5', label: 'HYCOM / ORAS5' },
                      ].map((src) => (
                        <button
                          key={src.id}
                          onClick={() => updateParam('model_source', src.id)}
                          className={`py-1.5 rounded-lg text-[11px] font-medium border transition cursor-pointer ${
                            params.model_source === src.id
                              ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                              : 'bg-slate-950 text-slate-400 border-slate-800 hover:text-slate-200'
                          }`}
                        >
                          {src.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Method Selection */}
                <div className="pt-2.5 border-t border-slate-800/80 space-y-2.5">
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">Primary Assimilation Method</label>
                    <select
                      value={params.method_id}
                      onChange={(e) => updateParam('method_id', e.target.value)}
                      className="w-full rounded-lg bg-slate-950 border border-cyan-500/40 px-2.5 py-1.5 text-xs text-cyan-100 focus:border-cyan-400 focus:outline-none"
                    >
                      {(metadata?.methods || []).map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name.includes(m.family) ? m.name : `${m.name} (${m.family})`}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">Comparison Baseline</label>
                    <select
                      value={params.compare_method_id}
                      onChange={(e) => updateParam('compare_method_id', e.target.value)}
                      className="w-full rounded-lg bg-slate-950 border border-slate-700/80 px-2.5 py-1.5 text-xs text-violet-200 focus:border-violet-400 focus:outline-none"
                    >
                      {(metadata?.methods || []).map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* Observing System Dials (RQ1) */}
                <div className="pt-2.5 border-t border-slate-800/80 space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                    <CloudRain className="w-3.5 h-3.5 text-cyan-400" /> Observing-System Dials (OSSE)
                  </div>
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-slate-400">Argo Float Density</span>
                      <span className="font-mono text-emerald-300">{params.argo_sparsity_pct}%</span>
                    </div>
                    <input
                      type="range"
                      min={25}
                      max={200}
                      step={25}
                      value={params.argo_sparsity_pct}
                      onChange={(e) => updateParam('argo_sparsity_pct', Number(e.target.value))}
                      className="w-full accent-emerald-400 cursor-pointer"
                    />
                    <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                      <span>25% sparse</span>
                      <span>100% real</span>
                      <span>200% dense</span>
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-slate-400">Satellite Cloud Fraction</span>
                      <span className="font-mono text-slate-200">{Math.round(params.cloud_fraction * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min={20}
                      max={80}
                      step={5}
                      value={Math.round(params.cloud_fraction * 100)}
                      onChange={(e) => updateParam('cloud_fraction', Number(e.target.value) / 100)}
                      className="w-full accent-cyan-400 cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-slate-400">Ensemble Samples (N)</span>
                      <span className="font-mono text-cyan-300">{params.n_samples}</span>
                    </div>
                    <input
                      type="range"
                      min={6}
                      max={28}
                      step={2}
                      value={params.n_samples}
                      onChange={(e) => updateParam('n_samples', Number(e.target.value))}
                      className="w-full accent-cyan-400 cursor-pointer"
                    />
                  </div>
                </div>

                {/* PhyDA-Ocean Interactive Ablation Toggles */}
                {params.method_id === 'phyda_ocean' && (
                  <div className="pt-2.5 border-t border-slate-800/80 space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-cyan-300 flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5" /> PhyDA-Ocean Guidance Switches
                    </div>
                    {[
                      { k: 'use_static_stability' as const, label: 'TEOS-10 Static Stability (H5)' },
                      { k: 'use_steric_ssh' as const, label: 'Steric SSH Heat Coupling' },
                      { k: 'use_vertical_smoothness' as const, label: 'Sub-MLD Vertical Smoothness' },
                      { k: 'use_learned_obs_error' as const, label: 'Learned Heteroscedastic ObsError' },
                      { k: 'use_temporal_window' as const, label: 'SDA 3-Day Temporal Window' },
                      { k: 'use_conformal_calibration' as const, label: 'Split-Conformal Calibration (H3)' },
                    ].map((sw) => (
                      <label key={sw.k} className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
                        <span>{sw.label}</span>
                        <input
                          type="checkbox"
                          checked={params[sw.k]}
                          onChange={(e) => updateParam(sw.k, e.target.checked)}
                          className="accent-cyan-400 w-3.5 h-3.5 cursor-pointer"
                        />
                      </label>
                    ))}
                    <div className="pt-1">
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-400">DPS Guidance Scale (ζ)</span>
                        <span className="font-mono text-cyan-300">{params.guidance_scale.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.4}
                        max={1.8}
                        step={0.1}
                        value={params.guidance_scale}
                        onChange={(e) => updateParam('guidance_scale', Number(e.target.value))}
                        className="w-full accent-cyan-400 cursor-pointer"
                      />
                    </div>
                  </div>
                )}

                <button
                  onClick={() => runAssimilation(params)}
                  disabled={assimLoading}
                  className="w-full mt-1 py-2 rounded-xl text-xs font-semibold bg-gradient-to-r from-cyan-500 to-blue-500 text-slate-950 hover:from-cyan-400 hover:to-blue-400 disabled:opacity-50 transition cursor-pointer"
                >
                  {assimLoading ? 'Sampling Posterior Ocean States…' : 'Assimilate & Update 3D Ocean'}
                </button>
              </div>
            </aside>

            {/* Main 9-column Visual Workspace */}
            <section className="lg:col-span-9 flex flex-col gap-4">
              {/* Top KPI Scorecards */}
              {pMet && cMet && (
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                  {[
                    {
                      label: '100 m CRPS ↓',
                      val: `${pMet.crps_100m.toFixed(3)}°C`,
                      sub: `vs ${cMet.crps_100m.toFixed(3)} (${cMet.method_id})`,
                      color: 'text-cyan-300',
                    },
                    {
                      label: 'Sub MHW CSI ↑',
                      val: pMet.mhw_csi_subsurface.toFixed(3),
                      sub: `vs ${cMet.mhw_csi_subsurface.toFixed(3)} baseline`,
                      color: 'text-amber-300',
                    },
                    {
                      label: '<100km Spec Ratio',
                      val: pMet.spectral_ratio_sub100km.toFixed(2),
                      sub: `vs ${cMet.spectral_ratio_sub100km.toFixed(2)} (target 0.8–1.2)`,
                      color:
                        pMet.spectral_ratio_sub100km >= 0.8 && pMet.spectral_ratio_sub100km <= 1.2
                          ? 'text-emerald-300'
                          : 'text-rose-300',
                    },
                    {
                      label: '90% Coverage',
                      val: `${pMet.coverage_90_pct.toFixed(1)}%`,
                      sub: `Target 85–95% (vs ${cMet.coverage_90_pct.toFixed(0)}%)`,
                      color:
                        pMet.coverage_90_pct >= 85 && pMet.coverage_90_pct <= 95 ? 'text-emerald-300' : 'text-amber-300',
                    },
                    {
                      label: 'Density Inv % ↓',
                      val: `${pMet.density_inversion_cell_pct.toFixed(2)}%`,
                      sub: `TEOS-10 static stability`,
                      color: pMet.density_inversion_cell_pct <= 0.2 ? 'text-emerald-300' : 'text-rose-400',
                    },
                    {
                      label: '3D RMSE / MLD',
                      val: `${pMet.rmse_3d.toFixed(3)}°C`,
                      sub: `MLD MAE ${pMet.mld_mae_m.toFixed(1)}m · ${pMet.estimated_gpu_sec.toFixed(2)}s`,
                      color: 'text-white',
                    },
                  ].map((kpi) => (
                    <div key={kpi.label} className="glass-panel rounded-xl px-3 py-2.5">
                      <div className="text-[10px] uppercase tracking-wider text-slate-400">{kpi.label}</div>
                      <div className={`text-lg font-bold font-mono mt-0.5 ${kpi.color}`}>{kpi.val}</div>
                      <div className="text-[10px] text-slate-400 truncate">{kpi.sub}</div>
                    </div>
                  ))}
                </div>
              )}

              {assimData ? (
                <>
                  {/* Interactive 3D Cut-Away + Vertical Profile Probe side-by-side */}
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                    <div className="lg:col-span-7">
                      <OceanCutaway3D
                        data={assimData}
                        viewMode={cubeViewMode}
                        onChangeViewMode={setCubeViewMode}
                        sampleIndex={sampleIndex}
                        onChangeSampleIndex={setSampleIndex}
                        depthIdx={depthIdx}
                        cutLatIdx={cutLatIdx}
                        cutLonIdx={cutLonIdx}
                        onChangeDepthIdx={setDepthIdx}
                        onChangeCutLatIdx={setCutLatIdx}
                        onChangeCutLonIdx={setCutLonIdx}
                        showClouds={showClouds}
                        showArgoPins={showArgoPins}
                        showMhwOutline={showMhwOutline}
                        onToggleClouds={() => setShowClouds((v) => !v)}
                        onToggleArgoPins={() => setShowArgoPins((v) => !v)}
                        onToggleMhwOutline={() => setShowMhwOutline((v) => !v)}
                      />
                    </div>
                    <div className="lg:col-span-5">
                      <VerticalProfileChart data={assimData} probeCell={probeCell} />
                    </div>
                  </div>

                  {/* Synchronized 4-Panel Horizontal Depth Slice */}
                  <SpatialSliceViewer
                    data={assimData}
                    depthIdx={depthIdx}
                    sampleIndex={sampleIndex}
                    probeCell={probeCell}
                    onSelectCell={(iy, ix) => setProbeCell({ iy, ix })}
                  />

                  {/* Live Uncertainty & Error Diagnostics */}
                  <UncertaintyDiagnostics primary={assimData.metrics.primary} compare={assimData.metrics.compare} />
                </>
              ) : (
                <div className="glass-panel rounded-2xl p-16 flex flex-col items-center justify-center gap-3">
                  <RefreshCw className="w-8 h-8 text-cyan-400 animate-spin" />
                  <div className="text-sm font-semibold text-white">Initializing PhyDA-Ocean Assimilation Engine…</div>
                </div>
              )}
            </section>
          </div>
        )}

        {/* ==================== TAB 2: OPERATIONAL MHW MONITOR ==================== */}
        {activeTab === 'mhw' && assimData && <MarineHeatwaveMonitor data={assimData} basin={currentBasin} />}

        {/* ==================== TAB 3: RESEARCH BENCHMARKS E1–E7 ==================== */}
        {activeTab === 'benchmarks' && (
          <ResearchBenchmarks suite={suite} loading={suiteLoading} onRefreshSuite={loadSuite} />
        )}

        {/* ==================== TAB 4: PHYDA-OCEAN METHODOLOGY ==================== */}
        {activeTab === 'architecture' && <PhyDAArchitectureView />}
      </main>
    </div>
  )
}

export default App
