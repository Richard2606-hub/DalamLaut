# DalamLaut — PhyDA-Ocean: 3D Ocean Temperature Assimilation & Marine Heatwave Monitor

**Physics-Guided Latent Diffusion Posterior Sampling (`PhyDA-Ocean`)** for reconstructing 3D ocean temperature (0–1000 m) and subsurface marine heatwaves from sparse Argo float profiles, cloud-gapped satellite infrared SST, and radar altimetry SSH across Southeast Asian seas (South China Sea, Sulu–Sulawesi Seas, Andaman Sea & Malacca Approaches).

## Key Features
- **Interactive 3D Ocean Cut-Away & Assimilation Studio**: Rotatable 3D ocean volume with depth/lat/lon cut-away sliders, Argo float pins, cloud-mask overlay, Marine Heatwave core contours, individual diffusion sample animation, and click-to-probe 0–500 m vertical temperature profiles (with Hobday p90 threshold, MLD, and 20 °C isotherm markers).
- **Operational MHW Reef & Fisheries Monitor**: Translates 3D ocean reconstructions into ecological risk zones for shallow coral reefs (0–30 m), mesophotic reefs (30–100 m), and pelagic fisheries (100–300 m), with 3D MHW volume ($\text{km}^3$), max warm-layer depth, and posterior exceedance probability maps.
- **Complete 12-Method Benchmark Suite**:
  - Classical: Climatology + Persistence, Optimal Interpolation (OI), DINEOF (EOF gap-filling)
  - Regression DL: 3D U-Net, ConvLSTM / Temporal U-Net, 4DVarNet Learned Variational Assimilation
  - Regression Uncertainty: U-Net + MC Dropout, U-Net Deep Ensemble (5 seeds)
  - Diffusion: Amortised Conditional Diffusion, Unconditional Prior + Plain DPS, SDA Windowed Assimilation, and **PhyDA-Ocean (Proposed)**
- **PhyDA-Ocean Interactive Components & Ablations**: 3D Conv VAE + Karras EDM latent prior, annealed DPS observation guidance, learned heteroscedastic `ObsErrorNet` (cloud-edge SST & eddy-front Argo error), differentiable TEOS-10 static stability, steric SSH coupling, sub-MLD vertical smoothness, 3-day SDA temporal windowing, and split-conformal spread calibration.
- **Full Experiments E1–E7 & Hypothesis Verification (H1–H5)**:
  - `E1`: All 12 methods at real sparsity (100% Argo, 60% cloud) + weekly paired block bootstrap, Wilcoxon, Friedman/Nemenyi CD, and Holm-Bonferroni statistics.
  - `E2`: Argo sparsity (25%–200%) & cloud fraction (20%–80%) sweeps.
  - `E3`: 2D isotropic wavenumber power spectra (50 m & 150 m), `<100 km` spectral ratio, MLD & 20 °C isotherm realism.
  - `E4`: 3D Marine Heatwave event evaluation (2019–2020 & 2023–2024 events).
  - `E5`: 10-configuration PhyDA-Ocean ablation suite.
  - `E6`: Zero-shot cross-basin (Western Pacific → SEA seas) and cross-model (`GLORYS12V1` → `HYCOM/ORAS5`) transfer tests.
  - `E7`: 20% withheld Argo float validation with custom Argo CSV upload (`float_id,lat,lon,depth_m,temp_c`).
  - **IEEE Report Exporter**: One-click copy/download of IEEE LaTeX tables, Markdown summaries, and full JSON results.

## Quick Start

### 1. Backend (FastAPI + PyTorch)
```powershell
# Activate / use project venv
.\.venv\Scripts\python.exe -m pytest backend/tests/test_dalamlaut.py -v

# Optional: run full CLI benchmark suite (caches checkpoints & E1-E7 JSON)
.\.venv\Scripts\python.exe backend\run_benchmarks.py

# Start REST API server on port 8012
cd backend
..\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8012
```

### 2. Frontend (React + Vite + TypeScript + Tailwind)
```powershell
cd frontend
npm install
npm run dev
```
Open **http://127.0.0.1:5173** in your browser.

## Project Layout
```
backend/
  api.py                       # FastAPI REST endpoints
  run_benchmarks.py            # CLI trainer & E1-E7 benchmark runner
  dalamlaut/
    config.py                  # Basins, vertical levels, events, splits
    physics.py                 # TEOS-10 density, steric SSH, MLD, Z20, 3D Hobday MHW, 2D spectra
    ocean_data.py              # GLORYS12V1 & HYCOM/ORAS5 3D ocean generators + Argo CSV parser
    osse.py                    # Cloud masks, SST/SSH/Argo simulator, sparsity dials, E7 withholding
    models/
      classical.py             # Climatology+Persistence, OI, DINEOF
      neural.py                # PyTorch U-Net, ConvLSTM, 4DVarNet, MC Dropout, 5-seed Ensemble
      phyda.py                 # PyTorch VAE, EDM Denoiser, ObsErrorNet, DPS/SDA/PhyDA-Ocean
    training.py                # ModelHub trainer, split-conformal calibration & checkpointing
    metrics.py                 # CRPS, Energy Score, Spread-Skill, Rank Hist, MHW CSI, Bootstrap/Friedman/Holm
    experiments.py             # E1-E7 orchestrator + IEEE LaTeX/MD exporter
  tests/test_dalamlaut.py      # Unit & FastAPI integration tests
frontend/
  src/
    App.tsx                    # Main 4-tab application shell & OSSE controls
    components/
      OceanCutaway3D.tsx       # Interactive rotatable 3D ocean cut-away cube
      SpatialSliceViewer.tsx   # Synchronized 4-panel horizontal slice + click-to-probe
      VerticalProfileChart.tsx # 0-500 m vertical temperature & MHW profile chart
      UncertaintyDiagnostics.tsx # Spread-skill, Rank histogram, Error vs Depth & Argo distance
      MarineHeatwaveMonitor.tsx  # Coral reef & fisheries operational monitor
      ResearchBenchmarks.tsx   # H1-H5 board, E1-E7 interactive views, CSV upload & IEEE export
      PhyDAArchitectureView.tsx  # 6-component PhyDA-Ocean methodology guide
```

> **Research Notice:** Outputs are experimental research reconstructions built on public datasets and OSSE simulations, not official operational marine forecasts.
