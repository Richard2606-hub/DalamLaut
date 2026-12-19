# DalamLaut: Can Diffusion-Based Data Assimilation Reconstruct the Hidden Ocean Below Marine Heatwaves?

**Research Question, Hypotheses, and a Proposed Method — PhyDA-Ocean (Physics-Guided Latent Diffusion Posterior Sampling) — for 3D Ocean Temperature Reconstruction from Sparse Floats and Cloudy Satellites in Southeast Asian Seas**

**Sector:** Oceanography / marine science — ocean state estimation and marine heatwave monitoring (South China Sea, Sulu–Sulawesi Seas, Strait of Malacca approaches; relevant to fisheries, coral reef managers and met-ocean services) · **Track:** Research-based (UCCD3094 Assignment 2) · **Framework:** PyTorch / diffusers-style EDM latent diffusion / xarray + Copernicus Marine Toolbox / argopy / scipy + scikit-learn (OI, EOF) / properscoring (CRPS) / statsmodels

**Short Description:**
Marine heatwaves (long periods of unusually warm sea water) bleach coral reefs and harm fisheries across Southeast Asia, but they do not stop at the surface. Satellites see only the sea **surface** (and not through clouds for infrared), while Argo floats measure **below** the surface at only a few scattered points every ten days. Building a full 3D picture of ocean temperature from such sparse data is a classic **data assimilation** problem. Deep learning has been used for this with regression networks (U-Nets, ConvLSTMs, 4DVarNet), but these produce one blurred "average" answer with no honest uncertainty. A newer idea is **diffusion-model posterior sampling**: train a generative model of realistic ocean states, then sample states that agree with the observations — giving many plausible ocean states and calibrated uncertainty. **DalamLaut** ("deep sea") runs a controlled observing-system simulation study comparing classical interpolation, regression deep learning and diffusion-based assimilation for reconstructing 3D temperature during marine heatwaves, and proposes **PhyDA-Ocean**, a latent diffusion posterior sampler with physics guidance and a learned observation-error model.

*Daily proposal series — Proposal #44 (Research track, Oceanography). Prepared by Claude scheduled run, 21 November 2026.*

---

## 1. Research Question

**Main question.** Do diffusion-based posterior samplers reconstruct subsurface ocean temperature during marine heatwaves more accurately, more realistically (correct small-scale structure) and with better-calibrated uncertainty than optimal interpolation and regression deep learning, when only sparse Argo profiles and cloud-gapped satellite surface fields are available?

**Sub-questions**
- **RQ1 (accuracy vs sparsity).** How does reconstruction error change as the number of Argo profiles and the cloud fraction vary?
- **RQ2 (realism).** Do regression models smooth away mesoscale eddies and thin warm layers (seen in wavenumber spectra and mixed-layer depth errors), and do generative samplers avoid this?
- **RQ3 (uncertainty).** Are ensemble spreads from diffusion samplers calibrated (CRPS, spread–skill, coverage), and do they correctly widen far from observations?
- **RQ4 (events).** Which methods best recover the **subsurface depth and volume** of marine heatwaves (not only the surface area)?
- **RQ5 (transfer).** Does a model trained in one basin (e.g., western Pacific) transfer to the South China Sea / Sulu–Sulawesi, and to a different ocean model used as "truth"?

## 2. Why This Fits the Research Track
- Clear question with controlled **observing-system simulation experiments (OSSEs)**, where the true ocean is known, plus real-data validation with withheld Argo floats.
- **New sector** for the series (oceanography untouched; earlier marine work was coral imagery #7, aquaculture #40 and shipping #21).
- **New technique family** for the series: **diffusion-model posterior sampling for inverse problems / score-based data assimilation** (diffusion was used before only to *generate* data or images, never as a Bayesian inverse solver), combined with physics-constraint guidance.

## 3. Background and Related Work (verify and cite)
- **Marine heatwaves:** definition and categories (Hobday et al., 2016, 2018); subsurface MHWs often differ from surface ones.
- **Classical reconstruction:** optimal interpolation (OI); DINEOF EOF-based gap filling (Beckers & Rixen, 2003); ARMOR3D (combines satellite + in situ); reanalyses such as GLORYS12 (Lellouche et al., 2021).
- **Deep-learning interpolation:** 4DVarNet — learned variational assimilation (Fablet et al., 2021) and the SSH mapping data challenges; U-Net / ConvLSTM subsurface temperature reconstruction from surface data (several 2019–2024 studies).
- **Diffusion for inverse problems:** Diffusion Posterior Sampling, DPS (Chung et al., ICLR 2023); score-based data assimilation, SDA (Rozet & Louppe, NeurIPS 2023); DiffDA for weather (Huang et al., 2024); EDM training (Karras et al., 2022); latent diffusion (Rombach et al., 2022).
- **ML ocean emulators** (e.g., Samudra, 2025; XiHe, WenHai) — show learned ocean dynamics are feasible, but do not focus on sparse-observation reconstruction with uncertainty.

**Gap.** No controlled comparison of regression vs diffusion posterior sampling for **3D** ocean reconstruction in tropical marginal seas, with **event-level (marine heatwave) and spectral realism** metrics and calibrated uncertainty.

## 4. Hypotheses
- **H1.** At realistic sparsity (≈ 1 Argo profile per 3°×3° per 10 days, 60% cloud), regression DL (U-Net, 4DVarNet-style) beats OI by ≥ 10% RMSE, and diffusion samplers' ensemble mean matches regression RMSE within 5%.
- **H2.** Regression models lose ≥ 30% of variance at scales < 100 km (spectral ratio), while diffusion samples keep the spectral ratio within 0.8–1.2.
- **H3.** Diffusion ensembles achieve lower CRPS than regression + MC-dropout/deep-ensemble baselines and 90% intervals with 85–95% coverage.
- **H4.** PhyDA-Ocean improves subsurface MHW detection (CSI for the 3D heatwave volume) by ≥ 0.05 over the best non-diffusion method, and over plain DPS.
- **H5.** Physics guidance (stable stratification, smoothness of the vertical profile, thermal-wind consistency with sea level) reduces physically impossible samples (density inversions) by ≥ 50% vs unguided DPS.

## 5. Data

| Dataset | Use |
|---|---|
| **GLORYS12V1** reanalysis (1/12°, 50 levels; 1993–present) | Prior training data (ocean states) and OSSE truth |
| **Second ocean product** (e.g., HYCOM reanalysis or ORAS5) | "Different-model truth" transfer test (RQ5) |
| **Argo** profiles (argopy; real float positions) | Real sampling patterns for OSSEs; real-data test with withheld floats |
| **OSTIA / MUR SST** and **CMEMS L3 SST** with real cloud masks | Surface observations; real cloud gaps applied to OSSE truth |
| **DUACS altimetry SSH/SLA** | Surface height observation (relates to subsurface heat content) |
| **Marine heatwave catalogues** computed with Hobday method on 1993–2022 climatology | Event labels (surface and subsurface) |
| Regions | Training: western Pacific + Indian Ocean boxes; test: South China Sea, Sulu–Sulawesi, Andaman Sea; event years e.g. 1998, 2010, 2016, 2019–2020, 2023–2024 |

**Pre-registered splits:** train 1993–2014, validation 2015–2017, test 2018–2024 (contains major heatwaves); region-held-out test; model-held-out truth test.

## 6. Method

### 6.1 Observation simulation (OSSE)
- Take a held-out truth state (temperature at 0–1000 m, 20–30 levels, 1/4° regridded). Generate observations: SST with real cloud masks + noise, SSH with along-track or gridded noise, and Argo profiles at real float positions with instrument noise.
- **Sparsity dial:** 25%, 50%, 100%, 200% of real Argo density; cloud fraction 20–80%.

### 6.2 Baselines
1. Climatology + anomaly persistence.
2. Optimal interpolation (Gaussian covariance, tuned length scales) and DINEOF-style EOF reconstruction.
3. U-Net regression (surface fields + gridded Argo with masks → 3D temperature).
4. ConvLSTM / temporal U-Net using the last 30 days.
5. 4DVarNet-style learned variational assimilation.
6. U-Net deep ensemble (5 seeds) and MC dropout for uncertainty.
7. Unconditional diffusion prior + **DPS** (pixel space) and **SDA**-style windowed assimilation.
8. Conditional diffusion trained directly on (obs → state) pairs (amortised; must be retrained for each observing system).

### 6.3 Proposed: PhyDA-Ocean
1. **Latent prior.** A 3D convolutional VAE compresses 0–1000 m temperature + SSH into a latent; an **EDM latent diffusion** model learns the prior over latent states, conditioned on day-of-year and a coarse large-scale index (ENSO/IOD), so it learns realistic eddies and thermocline shapes.
2. **Posterior sampling with observation guidance.** At sampling time, use DPS-style gradients of the observation likelihood through the decoder, with an annealed guidance scale. Because the prior is unconditional, the **same model works for any observing system** (new floats, different cloud masks) without retraining.
3. **Learned observation-error model.** A small network predicts heteroscedastic error variance for each observation type (e.g., larger SST error near cloud edges, larger representativeness error for single Argo profiles in eddy-rich areas), trained on reanalysis-vs-observation residuals; it sets the likelihood weights.
4. **Physics guidance.** Extra guidance terms: (a) static stability — penalise density inversions (using temperature + climatological salinity via TEOS-10 approximation); (b) thermal-wind/steric consistency between SSH anomaly and integrated heat content; (c) vertical smoothness below the mixed layer.
5. **Temporal consistency.** Windowed sampling over 3–5 days with overlapping windows (SDA idea) so consecutive daily states are coherent.
6. **Calibration.** 20–50 samples per state; optional split-conformal rescaling of spread on validation data.

### 6.4 Analyses
- Error vs depth, vs distance to nearest Argo profile, vs cloud fraction.
- Wavenumber spectra at 50 m and 150 m; spectral ratio vs truth.
- Mixed-layer depth and thermocline (20 °C isotherm) depth error.
- MHW 3D event metrics: detection CSI, onset timing, maximum depth, heat-content anomaly.
- Spread–skill plots; rank histograms; physically impossible sample rate.
- Compute cost per reconstruction (GPU-seconds) — diffusion is slower; we report the trade-off.

### 6.5 Metrics and statistics
- RMSE, bias, anomaly correlation; CRPS, energy score, interval coverage; spectral ratio; MLD error; CSI/POD/FAR for MHW cells; density-inversion rate.
- Paired block bootstrap over test days (weekly blocks) for differences; Wilcoxon over regions; Friedman/Nemenyi across methods; Holm correction. Primary metrics pre-registered: CRPS at 100 m and subsurface MHW CSI in the South China Sea test.

## 7. Experiments

| # | Experiment | Hypothesis |
|---|---|---|
| E1 | All methods at real sparsity, OSSE truth = GLORYS test years | H1, H3 |
| E2 | Sparsity and cloud dial sweeps | H1, RQ1 |
| E3 | Spectral and MLD realism | H2 |
| E4 | Marine heatwave event evaluation (2019–2020, 2023–2024) | H4 |
| E5 | PhyDA-Ocean ablations: pixel vs latent; no physics guidance; fixed vs learned obs error; no temporal window; guidance scale | H4, H5 |
| E6 | Transfer: region-held-out; HYCOM/ORAS5 as truth | RQ5 |
| E7 | Real data: withhold 20% of real Argo floats, reconstruct, compare at withheld profiles | all |

## 8. Expected Contributions
1. A controlled benchmark of interpolation, regression DL and diffusion posterior sampling for 3D ocean temperature in Southeast Asian seas.
2. Evidence on the realism–accuracy–uncertainty trade-off, including when diffusion is not worth its compute.
3. **PhyDA-Ocean**, an observing-system-agnostic latent diffusion assimilator with learned observation errors and physics guidance.
4. Open OSSE scripts (sparsity/cloud dials) and a subsurface marine heatwave evaluation kit.

## 9. Limitations and Ethics
- OSSEs use reanalysis as truth, which itself contains model bias; the model-held-out truth test and real Argo withholding reduce but do not remove this.
- Salinity is treated with climatology in the stability term; full T–S reconstruction is future work.
- Limited compute forces 1/4° and ≤ 1000 m.
- Public data only; outputs are research products, not official ocean forecasts (those belong to agencies such as MetMalaysia and national oceanographic institutes).

## 10. Implementation

| Component | Choice |
|---|---|
| Data | Copernicus Marine Toolbox (GLORYS, SST, SSH), argopy (Argo), xarray/zarr cubes |
| Baselines | scikit-learn/numpy OI; DINEOF reimplementation; PyTorch U-Net/ConvLSTM; 4DVarNet open code |
| Diffusion | EDM-style latent diffusion in PyTorch; DPS/SDA samplers |
| Physics | gsw (TEOS-10) for density; custom differentiable terms |
| Metrics | properscoring/xskillscore, custom spectra and MHW detection (Hobday method) |
| Compute | 1×24 GB GPU, ~80–120 GPU-hours (latent space keeps it feasible) |
| Code tags | Tag 1: OSSE generator, PhyDA-Ocean, guidance terms, MHW 3D metrics; Tag 2: open baselines and data tools |

## 11. Report Outline (≤ 8 pages, IEEE) and Video
Introduction → Related work → Data and OSSE design → Methods → Results (accuracy, realism, uncertainty, events, transfer, real data) → Discussion → Limitations → Conclusion. **Video:** a 3D cut-away of the South China Sea during the 2020 heatwave — truth vs blurred regression vs diffusion samples, with the warm layer's depth revealed and the uncertainty widening away from Argo floats.

## 12. Team Split (4 members)

| Member | Focus |
|---|---|
| A | Data cubes, OSSE observation generator, Argo/cloud masks, MHW labels |
| B | Classical and regression baselines (OI, DINEOF, U-Net, ConvLSTM, 4DVarNet) |
| C | VAE + latent diffusion prior, DPS/SDA samplers, PhyDA-Ocean guidance |
| D | Metrics (CRPS, spectra, MLD, MHW 3D), statistics, transfer + real-data tests, report/video |

## 13. Four-Week Timeline

| Week | Deliverables |
|---|---|
| 1 | Data cubes, OSSE generator, OI/DINEOF, U-Net baseline |
| 2 | VAE + diffusion prior; DPS baseline; E1 |
| 3 | PhyDA-Ocean (obs-error model, physics guidance, windows); E2–E5 |
| 4 | E6–E7; statistics; report, slides, video |

## 14. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Diffusion training too slow for 3D | Latent space, fewer levels, smaller domain tiles |
| DPS unstable / poor fit to observations | Annealed guidance, more steps near end, SDA windowing, compare with conditional diffusion |
| Few heatwave events in test years | Pool multiple regions; use both surface and subsurface MHW definitions |
| Reanalysis truth bias | Model-held-out truth and real-Argo withholding tests |

## 15. Conclusion
Marine heatwaves are partly invisible from space. DalamLaut tests whether generative deep learning can fill in the hidden ocean honestly — showing not one smooth guess but a set of realistic possibilities — and proposes PhyDA-Ocean so that coral and fisheries managers in Southeast Asia could one day know not just *where* the sea is hot, but *how deep* the heat goes and how sure we are.

## References (verify and format in IEEE style)
[1] A. J. Hobday et al., "A hierarchical approach to defining marine heatwaves," *Progress in Oceanography*, 2016.
[2] J.-M. Beckers and M. Rixen, "EOF calculations and data filling from incomplete oceanographic datasets (DINEOF)," *J. Atmos. Oceanic Technol.*, 2003.
[3] J.-M. Lellouche et al., "The Copernicus global 1/12° oceanic and sea ice GLORYS12 reanalysis," *Frontiers in Earth Science*, 2021.
[4] R. Fablet et al., "Learning variational data assimilation models and solvers (4DVarNet)," *JAMES*, 2021.
[5] H. Chung et al., "Diffusion posterior sampling for general noisy inverse problems," *ICLR*, 2023.
[6] F. Rozet and G. Louppe, "Score-based data assimilation," *NeurIPS*, 2023.
[7] L. Huang et al., "DiffDA: A diffusion model for weather-scale data assimilation," *ICML*, 2024.
[8] T. Karras et al., "Elucidating the design space of diffusion-based generative models (EDM)," *NeurIPS*, 2022.
[9] R. Rombach et al., "High-resolution image synthesis with latent diffusion models," *CVPR*, 2022.
[10] C. J. Donlon et al., "The Operational Sea Surface Temperature and Sea Ice Analysis (OSTIA) system," *Remote Sensing of Environment*, 2012.
[11] Argo, "Argo float data and metadata from Global Data Assembly Centre (Argo GDAC)," SEANOE.
[12] S. Dheeshjith et al., "Samudra: An AI global ocean emulator for climate," *Geophysical Research Letters*, 2025.
