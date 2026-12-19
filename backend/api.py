"""FastAPI REST Server for DalamLaut / PhyDA-Ocean Interactive 3D Ocean Assimilation Platform."""

from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np

from dalamlaut.config import BASINS, DEPTH_LEVELS, EVENTS, METHOD_CATALOG, PRE_REGISTERED_SPLITS
from dalamlaut.experiments import (
    get_or_run_full_suite,
    run_experiment_e1,
    run_experiment_e2,
    run_experiment_e3,
    run_experiment_e4,
    run_experiment_e5,
    run_experiment_e6,
    run_experiment_e7,
)
from dalamlaut.metrics import evaluate_reconstruction
from dalamlaut.models.phyda import PhyDAConfig
from dalamlaut.ocean_data import (
    generate_ocean_sequence,
    generate_ocean_state,
    parse_custom_argo_csv,
)
from dalamlaut.osse import simulate_osse_observations
from dalamlaut.physics import compute_isotherm_depth, compute_mld, detect_mhw_3d
from dalamlaut.training import get_model_hub

app = FastAPI(
    title="DalamLaut — PhyDA-Ocean 3D Ocean Assimilation API",
    description="Physics-Guided Latent Diffusion Posterior Sampling for 3D Ocean Temperature & Marine Heatwave Reconstruction in Southeast Asian Seas.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AssimilateRequest(BaseModel):
    basin_id: str = Field(default="south_china_sea")
    event_id: str = Field(default="scs_2020_mhw")
    model_source: str = Field(default="glorys12v1")  # "glorys12v1" or "hycom_oras5"
    method_id: str = Field(default="phyda_ocean")
    compare_method_id: str = Field(default="unet")
    argo_sparsity_pct: float = Field(default=100.0, ge=25.0, le=200.0)
    cloud_fraction: float = Field(default=0.60, ge=0.0, le=0.90)
    n_samples: int = Field(default=16, ge=4, le=32)
    n_steps: int = Field(default=10, ge=4, le=20)
    guidance_scale: float = Field(default=1.0, ge=0.2, le=2.5)
    use_latent_space: bool = True
    use_static_stability: bool = True
    use_steric_ssh: bool = True
    use_vertical_smoothness: bool = True
    use_learned_obs_error: bool = True
    use_temporal_window: bool = True
    use_conformal_calibration: bool = True
    seed: int = 101


class CustomArgoE7Request(BaseModel):
    basin_id: str = "south_china_sea"
    event_id: str = "scs_2020_mhw"
    csv_text: Optional[str] = None
    withhold_fraction: float = Field(default=0.20, ge=0.10, le=0.50)
    n_samples: int = Field(default=12, ge=6, le=24)


def _round_list(arr: np.ndarray, decimals: int = 2):
    return np.round(np.asarray(arr, dtype=np.float64), decimals).tolist()


@app.get("/api/health")
def health():
    hub = get_model_hub()
    return {
        "status": "ok",
        "models_ready": hub.is_ready,
        "conformal_scale": round(hub.conformal_scale, 3),
        "n_methods": len(METHOD_CATALOG),
    }


@app.get("/api/metadata")
def get_metadata():
    return {
        "depths_m": [float(d) for d in DEPTH_LEVELS],
        "basins": [
            {
                "id": b.id,
                "name": b.name,
                "short_name": b.short_name,
                "split_role": b.split_role,
                "lat_range": list(b.lat_range),
                "lon_range": list(b.lon_range),
                "mean_sst": b.mean_sst,
                "thermocline_depth_m": b.thermocline_depth_m,
                "description": b.description,
                "coral_regions": list(b.coral_regions),
            }
            for b in BASINS.values()
        ],
        "events": [
            {
                "id": e.id,
                "name": e.name,
                "year": e.year,
                "day_of_year": e.day_of_year,
                "basin_default": e.basin_default,
                "enso_index": e.enso_index,
                "iod_index": e.iod_index,
                "mhw_intensity": e.mhw_intensity,
                "subsurface_depth_m": e.subsurface_depth_m,
                "split": e.split,
                "summary": e.summary,
            }
            for e in EVENTS.values()
        ],
        "methods": METHOD_CATALOG,
        "pre_registered_splits": PRE_REGISTERED_SPLITS,
    }


@app.post("/api/assimilate")
def run_live_assimilation(req: AssimilateRequest):
    """Run live interactive 3D ocean assimilation comparing the selected primary method
    (e.g., PhyDA-Ocean with custom physics/guidance toggles) vs a comparison baseline (e.g., U-Net or OI).
    Returns complete 3D temperature volumes, ensemble samples, uncertainty fields, 3D MHW diagnostics,
    and full evaluation metrics for interactive 3D cut-away visualization & vertical probing.
    """
    if req.basin_id not in BASINS:
        raise HTTPException(status_code=400, detail=f"Unknown basin_id: {req.basin_id}")
    if req.event_id not in EVENTS:
        raise HTTPException(status_code=400, detail=f"Unknown event_id: {req.event_id}")

    hub = get_model_hub()
    seq_states = generate_ocean_sequence(
        basin_id=req.basin_id,
        event_id=req.event_id,
        model_source=req.model_source,
        seed=req.seed,
        n_days=3,
        center_day_offset=0,
    )
    seq_obs = [
        simulate_osse_observations(
            s,
            argo_sparsity_pct=req.argo_sparsity_pct,
            cloud_fraction=req.cloud_fraction,
            seed=req.seed * 7 + d * 13 + 5,
        )
        for d, s in enumerate(seq_states)
    ]
    state = seq_states[1]
    obs = seq_obs[1]
    neighbors = [(seq_states[0], seq_obs[0]), (seq_states[2], seq_obs[2])]

    phyda_cfg = PhyDAConfig(
        n_samples=req.n_samples,
        n_steps=req.n_steps,
        guidance_scale=req.guidance_scale,
        use_latent_space=req.use_latent_space,
        use_static_stability=req.use_static_stability,
        use_steric_ssh=req.use_steric_ssh,
        use_vertical_smoothness=req.use_vertical_smoothness,
        use_learned_obs_error=req.use_learned_obs_error,
        use_temporal_window=req.use_temporal_window,
        use_conformal_calibration=req.use_conformal_calibration,
        conformal_scale=hub.conformal_scale,
        seed=req.seed + 9,
    )

    primary_res = hub.run_method(
        req.method_id,
        state,
        obs,
        neighbor_pairs=neighbors,
        phyda_cfg=phyda_cfg if req.method_id == "phyda_ocean" else None,
        n_samples=req.n_samples,
        seed=req.seed + 9,
    )
    compare_res = hub.run_method(
        req.compare_method_id,
        state,
        obs,
        neighbor_pairs=neighbors,
        n_samples=min(req.n_samples, 12),
        seed=req.seed + 19,
    )

    primary_metrics = evaluate_reconstruction(primary_res, state, obs)
    compare_metrics = evaluate_reconstruction(compare_res, state, obs)

    # 3D MHW & reef risk diagnostics
    mhw_truth = detect_mhw_3d(state.temp_3d, state.clim_mean_3d, state.clim_p90_3d, ocean_mask=state.ocean_mask)
    mhw_primary = detect_mhw_3d(primary_res.mean_temp_3d, state.clim_mean_3d, state.clim_p90_3d, ocean_mask=state.ocean_mask)
    mhw_compare = detect_mhw_3d(compare_res.mean_temp_3d, state.clim_mean_3d, state.clim_p90_3d, ocean_mask=state.ocean_mask)

    # Posterior exceedance probability P(T > T_p90) across 3D volume
    if primary_res.samples_temp_3d.shape[0] > 1:
        mhw_prob_3d = np.mean(primary_res.samples_temp_3d > state.clim_p90_3d[None, ...], axis=0).astype(np.float32)
    else:
        # Gaussian exceedance probability
        from scipy.stats import norm
        z_exc = (primary_res.mean_temp_3d - state.clim_p90_3d) / np.maximum(primary_res.std_temp_3d, 0.08)
        mhw_prob_3d = norm.cdf(z_exc).astype(np.float32)
    mhw_prob_3d = np.where(state.ocean_mask[None, :, :], mhw_prob_3d, 0.0)

    # Reef & Fisheries Depth Zone Risk breakdown (0-30 m shallow coral, 30-100 m mesophotic, 100-300 m pelagic)
    def _zone_risk(z_lo: float, z_hi: float) -> Dict[str, float]:
        z_idx = (DEPTH_LEVELS >= z_lo) & (DEPTH_LEVELS <= z_hi)
        oc = state.ocean_mask
        mean_prob = float(np.mean(mhw_prob_3d[z_idx][:, oc]) * 100.0)
        area_high_risk = float(np.mean(np.max(mhw_prob_3d[z_idx], axis=0)[oc] >= 0.5) * 100.0)
        peak_anom = float(np.max((primary_res.mean_temp_3d[z_idx] - state.clim_mean_3d[z_idx])[:, oc]))
        return {
            "mean_mhw_prob_pct": round(mean_prob, 1),
            "high_risk_area_pct": round(area_high_risk, 1),
            "peak_warm_anom_c": round(peak_anom, 2),
        }

    # Include up to 6 individual ensemble members for interactive sample flipper in 3D viewer
    max_send_samples = min(primary_res.samples_temp_3d.shape[0], 6)
    sample_list = [_round_list(primary_res.samples_temp_3d[m], 2) for m in range(max_send_samples)]

    # MLD & 20°C isotherm maps
    mld_truth = compute_mld(state.temp_3d)
    mld_primary = compute_mld(primary_res.mean_temp_3d)
    z20_truth = compute_isotherm_depth(state.temp_3d)
    z20_primary = compute_isotherm_depth(primary_res.mean_temp_3d)

    return {
        "grid": {
            "depths_m": [float(d) for d in state.depths],
            "lats": _round_list(state.lats, 2),
            "lons": _round_list(state.lons, 2),
            "ocean_mask": state.ocean_mask.astype(int).tolist(),
        },
        "context": {
            "basin_id": state.basin_id,
            "basin_name": BASINS[state.basin_id].name,
            "event_id": req.event_id,
            "event_name": EVENTS[req.event_id].name,
            "model_source": req.model_source,
            "year": state.year,
            "day_of_year": state.day_of_year,
            "enso_index": state.enso_index,
            "iod_index": state.iod_index,
            "cloud_fraction_actual": obs.cloud_fraction_actual,
            "n_argo_floats": obs.n_argo_floats,
        },
        "observations": {
            "cloud_mask": obs.cloud_mask.astype(int).tolist(),
            "sst_mask": obs.sst_mask.astype(int).tolist(),
            "sst_obs": np.where(obs.sst_mask, np.round(obs.sst_obs, 2), None).tolist(),
            "ssh_obs_cm": _round_list(obs.ssh_obs * 100.0, 2),
            "dist_to_argo_km": _round_list(obs.dist_to_argo_km, 1),
            "argo_floats": [
                {
                    "float_id": p["float_id"],
                    "iy": int(p["iy"]),
                    "ix": int(p["ix"]),
                    "lat": float(p["lat"]),
                    "lon": float(p["lon"]),
                    "temps": _round_list(p["temps"], 2),
                }
                for p in obs.argo_profiles
            ],
        },
        "fields": {
            "truth_temp_3d": _round_list(state.temp_3d, 2),
            "clim_mean_3d": _round_list(state.clim_mean_3d, 2),
            "clim_p90_3d": _round_list(state.clim_p90_3d, 2),
            "primary_mean_3d": _round_list(primary_res.mean_temp_3d, 2),
            "primary_std_3d": _round_list(primary_res.std_temp_3d, 3),
            "primary_samples_3d": sample_list,
            "compare_mean_3d": _round_list(compare_res.mean_temp_3d, 2),
            "compare_std_3d": _round_list(compare_res.std_temp_3d, 3),
            "mhw_prob_3d": _round_list(mhw_prob_3d, 3),
            "mhw_cat_truth_3d": mhw_truth["categories"].tolist(),
            "mhw_cat_primary_3d": mhw_primary["categories"].tolist(),
            "mhw_max_depth_truth": _round_list(mhw_truth["max_depth_map"], 1),
            "mhw_max_depth_primary": _round_list(mhw_primary["max_depth_map"], 1),
            "ohc_anom_primary": _round_list(mhw_primary["ohc_anom_mj_m2"], 1),
            "mld_truth": _round_list(mld_truth, 1),
            "mld_primary": _round_list(mld_primary, 1),
            "z20_truth": _round_list(z20_truth, 1),
            "z20_primary": _round_list(z20_primary, 1),
        },
        "mhw_summary": {
            "truth": {
                "volume_km3": mhw_truth["volume_km3"],
                "subsurface_volume_km3": mhw_truth["subsurface_volume_km3"],
                "max_depth_m": mhw_truth["max_depth_m"],
                "surface_mhw_pct": mhw_truth["surface_mhw_pct"],
                "mhw_50m_pct": mhw_truth["mhw_50m_pct"],
                "mhw_100m_pct": mhw_truth["mhw_100m_pct"],
                "mean_ohc_anom_mj_m2": mhw_truth["mean_ohc_anom_mj_m2"],
            },
            "primary": {
                "volume_km3": mhw_primary["volume_km3"],
                "subsurface_volume_km3": mhw_primary["subsurface_volume_km3"],
                "max_depth_m": mhw_primary["max_depth_m"],
                "surface_mhw_pct": mhw_primary["surface_mhw_pct"],
                "mhw_50m_pct": mhw_primary["mhw_50m_pct"],
                "mhw_100m_pct": mhw_primary["mhw_100m_pct"],
                "mean_ohc_anom_mj_m2": mhw_primary["mean_ohc_anom_mj_m2"],
            },
            "compare": {
                "volume_km3": mhw_compare["volume_km3"],
                "subsurface_volume_km3": mhw_compare["subsurface_volume_km3"],
                "max_depth_m": mhw_compare["max_depth_m"],
                "surface_mhw_pct": mhw_compare["surface_mhw_pct"],
                "mhw_50m_pct": mhw_compare["mhw_50m_pct"],
                "mhw_100m_pct": mhw_compare["mhw_100m_pct"],
                "mean_ohc_anom_mj_m2": mhw_compare["mean_ohc_anom_mj_m2"],
            },
            "reef_zones": {
                "shallow_coral_0_30m": _zone_risk(0.0, 30.0),
                "mesophotic_reef_30_100m": _zone_risk(30.0, 100.0),
                "pelagic_fishery_100_300m": _zone_risk(100.0, 300.0),
            },
        },
        "metrics": {
            "primary": primary_metrics,
            "compare": compare_metrics,
        },
    }


@app.get("/api/experiments/suite")
def get_experiments_suite(force_rerun: bool = False):
    """Return full E1–E7 experimental benchmark suite, H1–H5 hypothesis verdicts, and IEEE report tables."""
    return get_or_run_full_suite(force_rerun=force_rerun)


@app.get("/api/experiments/{exp_id}")
def run_single_experiment(exp_id: str, force_rerun: bool = False):
    exp_key = exp_id.upper()
    if not force_rerun:
        suite = get_or_run_full_suite(force_rerun=False)
        if exp_key in suite:
            return suite[exp_key]
    runners = {
        "E1": run_experiment_e1,
        "E2": run_experiment_e2,
        "E3": run_experiment_e3,
        "E4": run_experiment_e4,
        "E5": run_experiment_e5,
        "E6": run_experiment_e6,
        "E7": run_experiment_e7,
    }
    if exp_key not in runners:
        raise HTTPException(status_code=404, detail=f"Unknown experiment: {exp_id}")
    return runners[exp_key]()


@app.post("/api/experiments/e7/custom")
def run_e7_with_custom_argo(req: CustomArgoE7Request):
    """Run Experiment E7 (20% withheld Argo validation) using either simulated SEA floats
    or user-uploaded real Argo CSV profiles.
    """
    if req.basin_id not in BASINS:
        raise HTTPException(status_code=400, detail=f"Unknown basin_id: {req.basin_id}")
    custom_profiles = None
    if req.csv_text and req.csv_text.strip():
        state = generate_ocean_state(basin_id=req.basin_id, event_id=req.event_id, seed=505)
        try:
            custom_profiles = parse_custom_argo_csv(req.csv_text, state)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if len(custom_profiles) < 2:
            raise HTTPException(status_code=400, detail="Upload at least 2 distinct Argo floats (float_id) to allow 20% withholding.")
    return run_experiment_e7(
        basin_id=req.basin_id,
        event_id=req.event_id,
        custom_argo_profiles=custom_profiles,
        withhold_fraction=req.withhold_fraction,
        n_samples=req.n_samples,
    )


@app.get("/api/sample-argo-csv")
def get_sample_argo_csv(basin_id: str = "south_china_sea", event_id: str = "scs_2020_mhw"):
    """Generate a realistic sample Argo CSV file that users can download, inspect, edit, and upload to E7."""
    state = generate_ocean_state(basin_id=basin_id, event_id=event_id, seed=612)
    obs = simulate_osse_observations(state, argo_sparsity_pct=160.0, cloud_fraction=0.55, seed=613)
    lines = ["float_id,lat,lon,depth_m,temp_c"]
    for prof in obs.argo_profiles:
        for k, z_m in enumerate(DEPTH_LEVELS):
            lines.append(f"{prof['float_id']},{prof['lat']},{prof['lon']},{int(z_m)},{float(prof['temps'][k]):.2f}")
    return {"filename": f"argo_{basin_id}_{event_id}.csv", "csv_text": "\n".join(lines), "n_floats": len(obs.argo_profiles)}
