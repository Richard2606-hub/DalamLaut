import React from 'react'
import { BookOpen, Cpu, Gauge, Layers, ShieldCheck, Waves } from 'lucide-react'

export const PhyDAArchitectureView: React.FC = () => {
  const pillars = [
    {
      num: '01',
      title: '3D Conv VAE + EDM Latent Prior',
      icon: Layers,
      detail:
        'Compresses 20-level (0–1000 m) 3D ocean temperature anomalies + steric SSH into a compact latent space, where a Karras et al. (2022) EDM denoiser conditioned on day-of-year and ENSO/IOD learns sharp mesoscale eddies and tropical thermoclines.',
      formula: 'D_θ(z; σ, c) = c_skip(σ) z + c_out(σ) F_θ(c_in(σ) z, c_noise(σ), c)',
    },
    {
      num: '02',
      title: 'Observing-System-Agnostic DPS Posterior Sampling',
      icon: Cpu,
      detail:
        'Guides reverse diffusion via differentiable gradients of the observation likelihood through the VAE decoder with an annealed scale. Because the prior is unconditional on the sensor mask, one model works on any Argo float density or cloud pattern without retraining.',
      formula: 'z_{i-1} = EDM_step(z_i) − ζ_i ∇_{z_i} L_obs(H(Dec(ẑ_0)), y)',
    },
    {
      num: '03',
      title: 'Learned Heteroscedastic Observation-Error Model',
      icon: Gauge,
      detail:
        'A dedicated ObsErrorNet trained via Gaussian NLL on reanalysis-vs-observation residuals predicts spatially varying error variance: higher infrared SST error near cloud edges and larger Argo representativeness error inside energetic eddy fronts.',
      formula: 'w_obs(x, z) = 1 / σ̂_φ²(dist_cloud, ∇SST, EKE, z)',
    },
    {
      num: '04',
      title: 'Differentiable Ocean Physics Guidance (H5)',
      icon: ShieldCheck,
      detail:
        'Injects three physical oceanography constraints into the guidance energy: (a) TEOS-10 static density stability eliminating density inversions, (b) thermal-wind/steric SSH coupling linking radar altimetry to integrated subsurface heat content, and (c) sub-MLD vertical smoothness.',
      formula: 'L_phys = λ_1 Σ ReLU(ρ_k − ρ_{k+1})² + λ_2 ||η_obs − ∫α(z)ΔT dz||² + λ_3 ||∂²T/∂z²||²',
    },
    {
      num: '05',
      title: 'Overlapping Multi-Day Windowing (SDA)',
      icon: Waves,
      detail:
        'Inspired by Score-Based Data Assimilation (Rozet & Louppe, 2023), overlapping 3–5 day windows couple adjacent ocean states so clear-sky satellite passes and Argo floats from yesterday/tomorrow fill persistent tropical convective cloud holes coherently.',
      formula: 'p(x_{t-1:t+1} | y_{t-1:t+1}) ∝ p_prior(x_{t-1:t+1}) Π_τ p(y_τ | x_τ)',
    },
    {
      num: '06',
      title: 'Split-Conformal Calibrated Ensembles (H3)',
      icon: BookOpen,
      detail:
        'Draws N posterior ocean realizations and rescales ensemble spread with a split-conformal factor q̂ calibrated on the 2015–2017 validation split so 90% credible intervals reliably achieve 85–95% empirical coverage and widen naturally away from Argo floats.',
      formula: 'C_90(x) = [μ(x) − q̂·hw, μ(x) + q̂·hw],   P(T_true ∈ C_90) ∈ [85%, 95%]',
    },
  ]

  return (
    <div className="flex flex-col gap-5">
      <div className="glass-panel rounded-2xl p-5">
        <div className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
          Proposal #44 · UCCD3094 Research Track · Oceanography
        </div>
        <h2 className="text-xl font-bold text-white mt-1">
          PhyDA-Ocean: Physics-Guided Latent Diffusion Posterior Sampling
        </h2>
        <p className="text-sm text-slate-300 mt-2 max-w-4xl leading-relaxed">
          Marine heatwaves bleach coral reefs and stress fisheries across Southeast Asia, yet satellites observe only
          the cloud-gapped surface while Argo floats sample sparse vertical points every ~10 days. Regression networks
          (U-Nets, ConvLSTMs, 4DVarNet) produce one blurred average field with underdispersed uncertainty.{' '}
          <strong className="text-cyan-200">DalamLaut</strong> implements a controlled Observing-System Simulation
          Experiment (OSSE) benchmark across 12 methods and introduces <strong className="text-cyan-200">PhyDA-Ocean</strong>{' '}
          to sample physically consistent, mesoscale-sharp 3D ocean temperature ensembles.
        </p>

        {/* Pipeline Flowchart */}
        <div className="mt-5 grid grid-cols-1 md:grid-cols-5 gap-2 items-center text-xs">
          {[
            { t: 'Sparse Obs Input', s: 'Cloudy SST + SSH + Argo' },
            { t: 'ObsErrorNet', s: 'Cloud-edge & EKE σ̂(x,z)' },
            { t: 'EDM Latent Prior', s: 'VAE (20×24×24 → 8×6×6)' },
            { t: 'Guided DPS + SDA', s: 'Obs + TEOS-10 + Steric' },
            { t: 'Calibrated 3D Ensemble', s: 'Sharp Eddies + MHW Prob' },
          ].map((step, i) => (
            <div
              key={step.t}
              className="bg-slate-950/80 border border-cyan-500/25 rounded-xl p-3 text-center relative"
            >
              <div className="text-[10px] font-mono text-cyan-400 mb-0.5">STAGE {i + 1}</div>
              <div className="font-semibold text-white">{step.t}</div>
              <div className="text-[11px] text-slate-400 mt-0.5">{step.s}</div>
            </div>
          ))}
        </div>
      </div>

      {/* 6 Architectural Pillars */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {pillars.map((p) => {
          const Icon = p.icon
          return (
            <div key={p.num} className="glass-panel rounded-2xl p-4 flex flex-col justify-between gap-3">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-mono text-cyan-400 bg-cyan-500/10 border border-cyan-500/30 px-2 py-0.5 rounded">
                    Component {p.num}
                  </span>
                  <Icon className="w-4 h-4 text-cyan-400" />
                </div>
                <h3 className="text-sm font-semibold text-white">{p.title}</h3>
                <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">{p.detail}</p>
              </div>
              <div className="bg-slate-950/90 border border-slate-800 rounded-lg px-3 py-2 font-mono text-[11px] text-cyan-200 overflow-x-auto">
                {p.formula}
              </div>
            </div>
          )
        })}
      </div>

      {/* Pre-Registered Protocol & Limitations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="glass-panel rounded-2xl p-4">
          <h3 className="text-sm font-semibold text-white mb-2">Pre-Registered Data Splits &amp; Primary Metrics</h3>
          <ul className="text-xs text-slate-300 space-y-1.5 list-disc list-inside">
            <li>
              <strong className="text-white">Temporal Splits:</strong> Train 1993–2014 · Validation 2015–2017 · Test
              2018–2024 (2019–2020 &amp; 2023–2024 major marine heatwaves).
            </li>
            <li>
              <strong className="text-white">Spatial Transfer (RQ5):</strong> Trained on Western Pacific &amp; Eastern
              Indian Ocean boxes; zero-shot tested on South China Sea, Sulu–Sulawesi, and Andaman–Malacca.
            </li>
            <li>
              <strong className="text-white">Cross-Model Transfer (RQ5):</strong> Evaluated against distinct HYCOM/ORAS5
              thermocline &amp; eddy physics as truth.
            </li>
            <li>
              <strong className="text-white">Primary Pre-Registered Metrics:</strong> 100 m CRPS and South China Sea
              Subsurface Marine Heatwave CSI, verified via weekly paired block bootstrap, Wilcoxon, Friedman/Nemenyi,
              and Holm-Bonferroni correction.
            </li>
          </ul>
        </div>
        <div className="glass-panel rounded-2xl p-4">
          <h3 className="text-sm font-semibold text-white mb-2">Limitations, Ethics &amp; Key References</h3>
          <ul className="text-xs text-slate-300 space-y-1.5 list-disc list-inside">
            <li>OSSEs rely on reanalysis-style physics as truth; mitigated by HYCOM/ORAS5 transfer (E6) &amp; 20% withheld Argo validation (E7).</li>
            <li>Salinity uses tropical climatology in the TEOS-10 static stability term; coupled T–S assimilation is planned future work.</li>
            <li>Outputs are research products, not official operational warnings (MetMalaysia / national agencies).</li>
            <li className="text-slate-400">
              Citations: Hobday et al. (2016, 2018); Beckers &amp; Rixen (2003, DINEOF); Lellouche et al. (2021, GLORYS12);
              Fablet et al. (2021, 4DVarNet); Chung et al. (2023, DPS); Rozet &amp; Louppe (2023, SDA); Karras et al. (2022, EDM); Rombach et al. (2022).
            </li>
          </ul>
        </div>
      </div>
    </div>
  )
}
