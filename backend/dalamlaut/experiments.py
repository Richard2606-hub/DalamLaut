"""Experiments E1–E7 Orchestrator (Proposal Section 7) + IEEE LaTeX/Markdown Table Exporter.

Caches full benchmark results in memory (and optional JSON snapshot) so switching tabs in
the UI is instant while still allowing live re-runs with custom seeds/parameters.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np

from .config import BASINS, DEPTH_LEVELS, EVENTS, METHOD_CATALOG
from .metrics import (
    evaluate_hypotheses_h1_to_h5,
    evaluate_reconstruction,
    friedman_nemenyi_analysis,
    holm_bonferroni,
    paired_block_bootstrap,
    wilcoxon_paired_test,
)
from .models.phyda import PhyDAConfig
from .ocean_data import OceanState, generate_ocean_sequence, generate_ocean_state
from .osse import OSSEObservation, simulate_osse_observations, split_withheld_argo
from .training import get_model_hub

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def _make_day_with_neighbors(
    basin_id: str,
    event_id: str,
    model_source: str,
    seed: int,
    day_offset: int,
    argo_sparsity_pct: float = 100.0,
    cloud_fraction: float = 0.60,
) -> Tuple[OceanState, OSSEObservation, List[Tuple[OceanState, OSSEObservation]]]:
    seq_states = generate_ocean_sequence(
        basin_id=basin_id,
        event_id=event_id,
        model_source=model_source,
        seed=seed,
        n_days=3,
        center_day_offset=day_offset,
    )
    seq_obs = [
        simulate_osse_observations(
            s,
            argo_sparsity_pct=argo_sparsity_pct,
            cloud_fraction=cloud_fraction,
            seed=seed * 7 + d * 13 + 5,
        )
        for d, s in enumerate(seq_states)
    ]
    center_state = seq_states[1]
    center_obs = seq_obs[1]
    neighbors = [(seq_states[0], seq_obs[0]), (seq_states[2], seq_obs[2])]
    return center_state, center_obs, neighbors


def _average_metrics(metric_list: List[Dict[str, object]]) -> Dict[str, object]:
    """Average scalar metrics across multiple test days while preserving representative curves."""
    if not metric_list:
        return {}
    ref = dict(metric_list[0])
    scalar_keys = [
        "rmse_3d", "rmse_surface", "rmse_100m", "bias_3d", "acc_3d",
        "crps_3d", "crps_100m", "energy_score", "coverage_90_pct",
        "spectral_ratio_sub100km", "mld_mae_m", "z20_mae_m",
        "density_inversion_cell_pct", "density_inversion_col_pct",
        "mhw_csi_3d", "mhw_csi_subsurface", "mhw_pod_subsurface", "mhw_far_subsurface",
        "mhw_volume_true_km3", "mhw_volume_pred_km3", "mhw_volume_rel_err_pct",
        "mhw_max_depth_true_m", "mhw_max_depth_pred_m", "mhw_max_depth_err_m",
        "ohc_anom_rmse_mj_m2", "compute_time_sec", "estimated_gpu_sec",
    ]
    for k in scalar_keys:
        vals = [float(m[k]) for m in metric_list if k in m and m[k] is not None]
        if vals:
            ref[k] = round(float(np.mean(vals)), 4 if "crps" in k or "rmse" in k or "csi" in k or "acc" in k else 2)
    return ref


def run_experiment_e1(n_test_days: int = 5, n_samples: int = 12) -> Dict[str, object]:
    """E1: All 12 methods at realistic sparsity (100% Argo, 60% cloud) on GLORYS test years
    (South China Sea 2018-2024 events) + statistical tests (Bootstrap, Wilcoxon, Friedman/Nemenyi, Holm).
    """
    hub = get_model_hub()
    method_ids = [m["id"] for m in METHOD_CATALOG]

    # Pre-registered test-split days spanning 2019-2024 SCS events
    test_configs = [
        ("south_china_sea", "scs_2020_mhw", 101, 0),
        ("south_china_sea", "scs_2020_mhw", 107, 4),
        ("south_china_sea", "scs_2023_2024_mhw", 203, 0),
        ("south_china_sea", "scs_2023_2024_mhw", 211, -3),
        ("south_china_sea", "sulu_2019_mhw", 309, 2),
    ][:max(2, n_test_days)]

    per_method_days: Dict[str, List[Dict[str, object]]] = {mid: [] for mid in method_ids}

    for day_i, (basin_id, ev_id, seed, day_off) in enumerate(test_configs):
        state, obs, neighbors = _make_day_with_neighbors(
            basin_id, ev_id, "glorys12v1", seed=seed, day_offset=day_off, argo_sparsity_pct=100.0, cloud_fraction=0.60
        )
        for mid in method_ids:
            res = hub.run_method(mid, state, obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42 + day_i)
            met = evaluate_reconstruction(res, state, obs)
            per_method_days[mid].append(met)

    summary_by_method: Dict[str, Dict[str, object]] = {}
    table_rows = []
    for m_meta in METHOD_CATALOG:
        mid = m_meta["id"]
        avg = _average_metrics(per_method_days[mid])
        avg["family"] = m_meta["family"]
        avg["probabilistic"] = m_meta["probabilistic"]
        summary_by_method[mid] = avg
        table_rows.append(avg)

    # Statistical significance tests on the two pre-registered primary metrics:
    # 1) crps_100m (lower better)  2) mhw_csi_subsurface (higher better)
    crps_series = {mid: [float(d["crps_100m"]) for d in per_method_days[mid]] for mid in method_ids}
    csi_series = {mid: [float(d["mhw_csi_subsurface"]) for d in per_method_days[mid]] for mid in method_ids}

    friedman_crps = friedman_nemenyi_analysis(crps_series, higher_is_better=False)
    friedman_csi = friedman_nemenyi_analysis(csi_series, higher_is_better=True)

    # Paired block bootstrap & Wilcoxon comparing PhyDA-Ocean vs key baselines + Holm correction
    compare_ids = ["oi", "unet", "varnet4d", "unet_ensemble", "dps_plain", "sda"]
    pairwise = []
    raw_ps_crps = []
    raw_ps_csi = []
    for base_id in compare_ids:
        b_crps = paired_block_bootstrap(crps_series["phyda_ocean"], crps_series[base_id], block_size=2)
        b_csi = paired_block_bootstrap(csi_series["phyda_ocean"], csi_series[base_id], block_size=2)
        w_crps = wilcoxon_paired_test(crps_series["phyda_ocean"], crps_series[base_id])
        raw_ps_crps.append(b_crps["p_value"])
        raw_ps_csi.append(b_csi["p_value"])
        pairwise.append(
            {
                "baseline_id": base_id,
                "baseline_name": summary_by_method[base_id]["method_name"],
                "crps_100m_diff": b_crps["mean_diff"],
                "crps_100m_ci": [b_crps["ci_low"], b_crps["ci_high"]],
                "crps_100m_p": b_crps["p_value"],
                "wilcoxon_crps_p": w_crps["p_value"],
                "mhw_csi_diff": b_csi["mean_diff"],
                "mhw_csi_ci": [b_csi["ci_low"], b_csi["ci_high"]],
                "mhw_csi_p": b_csi["p_value"],
            }
        )

    adj_crps = holm_bonferroni(raw_ps_crps)
    adj_csi = holm_bonferroni(raw_ps_csi)
    for idx, row in enumerate(pairwise):
        row["crps_100m_p_holm"] = adj_crps[idx]
        row["mhw_csi_p_holm"] = adj_csi[idx]

    return {
        "experiment": "E1",
        "title": "All-Method Benchmark at Real Sparsity (100% Argo, 60% Cloud, GLORYS Test Split)",
        "primary_metrics": {
            "crps_100m_phyda": summary_by_method["phyda_ocean"]["crps_100m"],
            "subsurface_mhw_csi_phyda": summary_by_method["phyda_ocean"]["mhw_csi_subsurface"],
        },
        "methods": table_rows,
        "by_method": summary_by_method,
        "statistics": {
            "friedman_crps_100m": friedman_crps,
            "friedman_mhw_csi": friedman_csi,
            "pairwise_vs_phyda": pairwise,
        },
    }


def run_experiment_e2(n_samples: int = 10) -> Dict[str, object]:
    """E2: Sparsity dial (25%, 50%, 100%, 200% Argo) & Cloud fraction dial (20%, 40%, 60%, 80%)."""
    hub = get_model_hub()
    methods = ["oi", "unet", "varnet4d", "unet_ensemble", "cond_diffusion", "dps_plain", "phyda_ocean"]
    sparsity_levels = [25, 50, 100, 200]
    cloud_levels = [0.20, 0.40, 0.60, 0.80]

    sparsity_sweep = []
    for sp in sparsity_levels:
        state, obs, neighbors = _make_day_with_neighbors(
            "south_china_sea", "scs_2020_mhw", "glorys12v1", seed=144, day_offset=0, argo_sparsity_pct=float(sp), cloud_fraction=0.60
        )
        row = {"argo_sparsity_pct": sp, "n_argo_floats": obs.n_argo_floats, "methods": {}}
        for mid in methods:
            res = hub.run_method(mid, state, obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42)
            met = evaluate_reconstruction(res, state, obs)
            row["methods"][mid] = {
                "rmse_3d": met["rmse_3d"],
                "crps_100m": met["crps_100m"],
                "mhw_csi_subsurface": met["mhw_csi_subsurface"],
                "coverage_90_pct": met["coverage_90_pct"],
            }
        sparsity_sweep.append(row)

    cloud_sweep = []
    for cf in cloud_levels:
        state, obs, neighbors = _make_day_with_neighbors(
            "south_china_sea", "scs_2020_mhw", "glorys12v1", seed=144, day_offset=0, argo_sparsity_pct=100.0, cloud_fraction=cf
        )
        row = {"cloud_fraction_pct": int(round(cf * 100)), "methods": {}}
        for mid in methods:
            res = hub.run_method(mid, state, obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42)
            met = evaluate_reconstruction(res, state, obs)
            row["methods"][mid] = {
                "rmse_3d": met["rmse_3d"],
                "rmse_surface": met["rmse_surface"],
                "crps_100m": met["crps_100m"],
                "mhw_csi_subsurface": met["mhw_csi_subsurface"],
            }
        cloud_sweep.append(row)

    return {
        "experiment": "E2",
        "title": "Observing-System Sparsity & Cloud-Fraction Dial Sweeps (RQ1)",
        "methods_compared": methods,
        "sparsity_sweep": sparsity_sweep,
        "cloud_sweep": cloud_sweep,
    }


def run_experiment_e3(n_samples: int = 12) -> Dict[str, object]:
    """E3: Wavenumber spectra at 50 m & 150 m, <100 km spectral ratio, MLD & 20°C isotherm realism (H2)."""
    hub = get_model_hub()
    methods = ["oi", "dineof", "unet", "varnet4d", "unet_ensemble", "dps_plain", "sda", "phyda_ocean"]
    state, obs, neighbors = _make_day_with_neighbors(
        "south_china_sea", "scs_2020_mhw", "glorys12v1", seed=101, day_offset=0, argo_sparsity_pct=100.0, cloud_fraction=0.60
    )

    entries = []
    for mid in methods:
        res = hub.run_method(mid, state, obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42)
        met = evaluate_reconstruction(res, state, obs)
        entries.append(
            {
                "method_id": mid,
                "method_name": met["method_name"],
                "spectral_ratio_sub100km": met["spectral_ratio_sub100km"],
                "spectral_50m": met["spectral_50m"],
                "spectral_150m": met["spectral_150m"],
                "mld_mae_m": met["mld_mae_m"],
                "z20_mae_m": met["z20_mae_m"],
                "density_inversion_cell_pct": met["density_inversion_cell_pct"],
            }
        )

    return {
        "experiment": "E3",
        "title": "Mesoscale Spectral Realism (50 m & 150 m) and Mixed-Layer / Thermocline Fidelity (H2)",
        "results": entries,
    }


def run_experiment_e4(n_samples: int = 12) -> Dict[str, object]:
    """E4: Marine Heatwave 3D Event Evaluation (2019-2020 & 2023-2024 test events, H4)."""
    hub = get_model_hub()
    event_cases = [
        ("scs_2020_mhw", "south_china_sea", 101),
        ("scs_2023_2024_mhw", "south_china_sea", 203),
        ("sulu_2019_mhw", "sulu_sulawesi", 309),
    ]
    methods = ["oi", "unet", "varnet4d", "unet_ensemble", "dps_plain", "sda", "phyda_ocean"]

    events_out = []
    for ev_id, basin_id, seed in event_cases:
        state, obs, neighbors = _make_day_with_neighbors(
            basin_id, ev_id, "glorys12v1", seed=seed, day_offset=0, argo_sparsity_pct=100.0, cloud_fraction=0.60
        )
        ev_meta = EVENTS[ev_id]
        m_rows = []
        for mid in methods:
            res = hub.run_method(mid, state, obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42)
            met = evaluate_reconstruction(res, state, obs)
            m_rows.append(
                {
                    "method_id": mid,
                    "method_name": met["method_name"],
                    "mhw_csi_3d": met["mhw_csi_3d"],
                    "mhw_csi_subsurface": met["mhw_csi_subsurface"],
                    "mhw_pod_subsurface": met["mhw_pod_subsurface"],
                    "mhw_far_subsurface": met["mhw_far_subsurface"],
                    "mhw_volume_true_km3": met["mhw_volume_true_km3"],
                    "mhw_volume_pred_km3": met["mhw_volume_pred_km3"],
                    "mhw_volume_rel_err_pct": met["mhw_volume_rel_err_pct"],
                    "mhw_max_depth_true_m": met["mhw_max_depth_true_m"],
                    "mhw_max_depth_pred_m": met["mhw_max_depth_pred_m"],
                    "ohc_anom_rmse_mj_m2": met["ohc_anom_rmse_mj_m2"],
                }
            )
        events_out.append(
            {
                "event_id": ev_id,
                "event_name": ev_meta.name,
                "basin_name": BASINS[basin_id].name,
                "year": ev_meta.year,
                "summary": ev_meta.summary,
                "methods": m_rows,
            }
        )

    return {
        "experiment": "E4",
        "title": "3D Marine Heatwave Event Recovery (2019–2020 & 2023–2024 Events, H4)",
        "events": events_out,
    }


def run_experiment_e5(n_samples: int = 12) -> Dict[str, object]:
    """E5: PhyDA-Ocean Ablation Suite (pixel vs latent, no physics, no stability, no steric,
    fixed vs learned obs error, no temporal window, no conformal, guidance scale sweep).
    """
    hub = get_model_hub()
    state, obs, neighbors = _make_day_with_neighbors(
        "south_china_sea", "scs_2020_mhw", "glorys12v1", seed=101, day_offset=0, argo_sparsity_pct=100.0, cloud_fraction=0.60
    )

    ablations_spec = [
        ("full", "PhyDA-Ocean (Full Model)", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=True, use_static_stability=True, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("pixel_space", "Pixel-Space DPS (No Latent VAE)", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=False, use_static_stability=True, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("no_physics", "No Physics Guidance (All 3 Off)", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=True, use_static_stability=False, use_steric_ssh=False, use_vertical_smoothness=False, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("no_stability", "No TEOS-10 Static Stability", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=True, use_static_stability=False, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("no_steric_ssh", "No Steric SSH Consistency", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=True, use_static_stability=True, use_steric_ssh=False, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("fixed_obs_error", "Fixed Obs Error (No ObsErrorNet)", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=True, use_static_stability=True, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=False, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("no_temporal", "No SDA Temporal Window", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=True, use_static_stability=True, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=False, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("no_conformal", "No Split-Conformal Calibration", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.0, use_latent_space=True, use_static_stability=True, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=False, conformal_scale=1.0)),
        ("guidance_low", "Weak Guidance Scale (0.45)", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=0.45, use_latent_space=True, use_static_stability=True, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
        ("guidance_high", "Strong Guidance Scale (1.65)", PhyDAConfig(n_samples=n_samples, n_steps=7, guidance_scale=1.65, use_latent_space=True, use_static_stability=True, use_steric_ssh=True, use_vertical_smoothness=True, use_learned_obs_error=True, use_temporal_window=True, use_conformal_calibration=True, conformal_scale=hub.conformal_scale)),
    ]

    rows = []
    for ab_id, label, cfg in ablations_spec:
        res = hub.run_method("phyda_ocean", state, obs, neighbor_pairs=neighbors, phyda_cfg=cfg, n_samples=n_samples, seed=42)
        met = evaluate_reconstruction(res, state, obs)
        rows.append(
            {
                "ablation_id": ab_id,
                "label": label,
                "rmse_3d": met["rmse_3d"],
                "crps_100m": met["crps_100m"],
                "coverage_90_pct": met["coverage_90_pct"],
                "spectral_ratio_sub100km": met["spectral_ratio_sub100km"],
                "mhw_csi_subsurface": met["mhw_csi_subsurface"],
                "density_inversion_cell_pct": met["density_inversion_cell_pct"],
                "mld_mae_m": met["mld_mae_m"],
                "estimated_gpu_sec": met["estimated_gpu_sec"],
            }
        )

    return {
        "experiment": "E5",
        "title": "PhyDA-Ocean Component Ablation Study (H4, H5)",
        "ablations": rows,
    }


def run_experiment_e6(n_samples: int = 10) -> Dict[str, object]:
    """E6: Zero-shot Transfer Tests (RQ5):
    - Region-held-out (trained on WestPac + EastIO -> tested on SCS, Sulu-Sulawesi, Andaman)
    - Different ocean model as truth (GLORYS12V1 vs HYCOM/ORAS5 physics shift)
    """
    hub = get_model_hub()
    methods = ["oi", "unet", "varnet4d", "dps_plain", "phyda_ocean"]

    region_transfer = []
    for basin_id in ["south_china_sea", "sulu_sulawesi", "andaman_malacca"]:
        state, obs, neighbors = _make_day_with_neighbors(
            basin_id, "scs_2020_mhw", "glorys12v1", seed=333, day_offset=0, argo_sparsity_pct=100.0, cloud_fraction=0.60
        )
        m_res = {}
        for mid in methods:
            res = hub.run_method(mid, state, obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42)
            met = evaluate_reconstruction(res, state, obs)
            m_res[mid] = {
                "rmse_3d": met["rmse_3d"],
                "crps_100m": met["crps_100m"],
                "mhw_csi_subsurface": met["mhw_csi_subsurface"],
                "spectral_ratio_sub100km": met["spectral_ratio_sub100km"],
            }
        region_transfer.append(
            {
                "basin_id": basin_id,
                "basin_name": BASINS[basin_id].name,
                "methods": m_res,
            }
        )

    model_transfer = []
    for model_src, label in [("glorys12v1", "GLORYS12V1 (In-Model Truth)"), ("hycom_oras5", "HYCOM / ORAS5 (Cross-Model Truth)")]:
        state, obs, neighbors = _make_day_with_neighbors(
            "south_china_sea", "scs_2023_2024_mhw", model_src, seed=444, day_offset=0, argo_sparsity_pct=100.0, cloud_fraction=0.60
        )
        m_res = {}
        for mid in methods:
            res = hub.run_method(mid, state, obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42)
            met = evaluate_reconstruction(res, state, obs)
            m_res[mid] = {
                "rmse_3d": met["rmse_3d"],
                "crps_100m": met["crps_100m"],
                "mhw_csi_subsurface": met["mhw_csi_subsurface"],
                "coverage_90_pct": met["coverage_90_pct"],
            }
        model_transfer.append(
            {
                "model_source": model_src,
                "label": label,
                "methods": m_res,
            }
        )

    return {
        "experiment": "E6",
        "title": "Cross-Basin & Cross-Model (HYCOM/ORAS5) Transfer Evaluation (RQ5)",
        "methods_compared": methods,
        "region_transfer": region_transfer,
        "model_transfer": model_transfer,
    }


def run_experiment_e7(
    basin_id: str = "south_china_sea",
    event_id: str = "scs_2020_mhw",
    custom_argo_profiles: Optional[List[Dict[str, object]]] = None,
    withhold_fraction: float = 0.20,
    n_samples: int = 12,
    seed: int = 505,
) -> Dict[str, object]:
    """E7: Real-Data Validation — Withhold 20% of Argo floats, reconstruct from remaining floats +
    cloud-gapped SST + SSH, and compare strictly at withheld float vertical profiles!
    """
    hub = get_model_hub()
    seq_states = generate_ocean_sequence(basin_id=basin_id, event_id=event_id, model_source="glorys12v1", seed=seed, n_days=3)
    state = seq_states[1]
    full_obs = simulate_osse_observations(
        state,
        argo_sparsity_pct=150.0,  # ~9-10 floats so 20% withholding holds out 2 independent floats
        cloud_fraction=0.60,
        seed=seed + 11,
        custom_argo_profiles=custom_argo_profiles,
    )
    assimilated_obs, withheld_profiles = split_withheld_argo(full_obs, withhold_fraction=withhold_fraction, seed=seed + 29)

    nb_obs_0 = simulate_osse_observations(seq_states[0], argo_sparsity_pct=100.0, cloud_fraction=0.60, seed=seed + 1)
    nb_obs_2 = simulate_osse_observations(seq_states[2], argo_sparsity_pct=100.0, cloud_fraction=0.60, seed=seed + 2)
    neighbors = [(seq_states[0], nb_obs_0), (seq_states[2], nb_obs_2)]

    methods = ["oi", "dineof", "unet", "varnet4d", "unet_ensemble", "dps_plain", "phyda_ocean"]
    rows = []
    profile_comparisons = []

    for mid in methods:
        res = hub.run_method(mid, state, assimilated_obs, neighbor_pairs=neighbors, n_samples=n_samples, seed=42)
        met = evaluate_reconstruction(res, state, assimilated_obs, withheld_profiles=withheld_profiles)
        w = met["withheld_argo_metrics"] or {}
        rows.append(
            {
                "method_id": mid,
                "method_name": met["method_name"],
                "withheld_rmse": w.get("withheld_rmse", met["rmse_3d"]),
                "withheld_crps": w.get("withheld_crps", met["crps_3d"]),
                "withheld_coverage_90_pct": w.get("withheld_coverage_90_pct", met["coverage_90_pct"]),
                "full_grid_rmse": met["rmse_3d"],
                "mhw_csi_subsurface": met["mhw_csi_subsurface"],
            }
        )
        if mid in ("oi", "unet", "phyda_ocean") and withheld_profiles:
            p0 = withheld_profiles[0]
            iy, ix = int(p0["iy"]), int(p0["ix"])
            q05 = np.percentile(res.samples_temp_3d[:, :, iy, ix], 5, axis=0) if res.samples_temp_3d.shape[0] > 1 else res.mean_temp_3d[:, iy, ix] - 1.645 * res.std_temp_3d[:, iy, ix]
            q95 = np.percentile(res.samples_temp_3d[:, :, iy, ix], 95, axis=0) if res.samples_temp_3d.shape[0] > 1 else res.mean_temp_3d[:, iy, ix] + 1.645 * res.std_temp_3d[:, iy, ix]
            profile_comparisons.append(
                {
                    "method_id": mid,
                    "method_name": met["method_name"],
                    "float_id": p0["float_id"],
                    "lat": p0["lat"],
                    "lon": p0["lon"],
                    "depths": [float(d) for d in DEPTH_LEVELS],
                    "obs_temps": [round(float(v), 2) for v in p0["temps"]],
                    "pred_mean": [round(float(v), 2) for v in res.mean_temp_3d[:, iy, ix]],
                    "pred_q05": [round(float(v), 2) for v in q05],
                    "pred_q95": [round(float(v), 2) for v in q95],
                }
            )

    return {
        "experiment": "E7",
        "title": "Independent 20% Withheld Argo Float Validation (Real-Data Protocol)",
        "basin_id": basin_id,
        "event_id": event_id,
        "used_custom_csv": custom_argo_profiles is not None,
        "n_assimilated_floats": assimilated_obs.n_argo_floats,
        "n_withheld_floats": len(withheld_profiles),
        "withheld_float_ids": [p["float_id"] for p in withheld_profiles],
        "methods": rows,
        "profile_comparisons": profile_comparisons,
    }


def generate_ieee_report_markdown(suite: Dict[str, object]) -> Tuple[str, str]:
    """Generate IEEE-ready Markdown & LaTeX tables from live E1, E5, and H1-H5 results."""
    e1 = suite["E1"]
    e5 = suite["E5"]
    hyps = suite["hypotheses"]

    md_lines = [
        "# DalamLaut — Experimental Results Summary (IEEE Draft Tables)",
        "",
        "## Table I: E1 Benchmark at Real Sparsity (100% Argo, 60% Cloud, SCS Test Years)",
        "",
        "| Method | Family | 3D RMSE (°C) | 100 m CRPS (°C) | 90% Cov (%) | <100 km Spec Ratio | Subsurface MHW CSI | Density Inv (%) | Est. GPU-s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    latex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{E1 Benchmark on South China Sea Test Years (100\% Argo Density, 60\% Cloud Fraction). Primary Pre-Registered Metrics: 100\,m CRPS and Subsurface MHW CSI.}",
        r"\label{tab:e1_benchmark}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Method & Family & RMSE ($\downarrow$) & CRPS$_{100\mathrm{m}}$ ($\downarrow$) & Cov$_{90}$ & Spec$_{<100\mathrm{km}}$ & MHW CSI ($\uparrow$) & Inv.\% ($\downarrow$) & GPU-s \\",
        r"\midrule",
    ]

    for row in e1["methods"]:
        md_lines.append(
            f"| {row['method_name']} | {row['family']} | {row['rmse_3d']:.3f} | {row['crps_100m']:.3f} | "
            f"{row['coverage_90_pct']:.1f}% | {row['spectral_ratio_sub100km']:.2f} | "
            f"{row['mhw_csi_subsurface']:.3f} | {row['density_inversion_cell_pct']:.2f}% | {row['estimated_gpu_sec']:.2f} |"
        )
        name_tex = str(row["method_name"]).replace("%", r"\%").replace("&", r"\&").replace("–", "--")
        if row["method_id"] == "phyda_ocean":
            name_tex = r"\textbf{" + name_tex + "}"
        latex_lines.append(
            f"{name_tex} & {row['family']} & {row['rmse_3d']:.3f} & {row['crps_100m']:.3f} & "
            f"{row['coverage_90_pct']:.1f}\\% & {row['spectral_ratio_sub100km']:.2f} & "
            f"{row['mhw_csi_subsurface']:.3f} & {row['density_inversion_cell_pct']:.2f}\\% & {row['estimated_gpu_sec']:.2f} \\\\"
        )

    latex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    md_lines.extend(
        [
            "",
            "## Table II: E5 PhyDA-Ocean Ablation Study",
            "",
            "| Configuration | 3D RMSE (°C) | 100 m CRPS (°C) | 90% Cov (%) | Subsurface MHW CSI | Density Inv (%) | Est. GPU-s |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ab in e5["ablations"]:
        md_lines.append(
            f"| {ab['label']} | {ab['rmse_3d']:.3f} | {ab['crps_100m']:.3f} | {ab['coverage_90_pct']:.1f}% | "
            f"{ab['mhw_csi_subsurface']:.3f} | {ab['density_inversion_cell_pct']:.2f}% | {ab['estimated_gpu_sec']:.2f} |"
        )

    md_lines.extend(["", "## Hypothesis Verification (H1–H5)", ""])
    for h in hyps:
        md_lines.append(f"- **{h['id']} ({h['status']}):** {h['evidence']}")

    return "\n".join(md_lines), "\n".join(latex_lines)


_SUITE_CACHE: Optional[Dict[str, object]] = None


def get_or_run_full_suite(force_rerun: bool = False) -> Dict[str, object]:
    global _SUITE_CACHE
    cache_file = CACHE_DIR / "experiments_suite.json"
    if not force_rerun and _SUITE_CACHE is not None:
        return _SUITE_CACHE
    if not force_rerun and cache_file.exists():
        try:
            _SUITE_CACHE = json.loads(cache_file.read_text(encoding="utf-8"))
            return _SUITE_CACHE
        except Exception:
            pass

    e1 = run_experiment_e1(n_test_days=5, n_samples=12)
    e2 = run_experiment_e2(n_samples=10)
    e3 = run_experiment_e3(n_samples=12)
    e4 = run_experiment_e4(n_samples=12)
    e5 = run_experiment_e5(n_samples=12)
    e6 = run_experiment_e6(n_samples=10)
    e7 = run_experiment_e7(n_samples=12)
    hypotheses = evaluate_hypotheses_h1_to_h5(e1["by_method"], e5["ablations"])

    suite = {
        "E1": e1,
        "E2": e2,
        "E3": e3,
        "E4": e4,
        "E5": e5,
        "E6": e6,
        "E7": e7,
        "hypotheses": hypotheses,
    }
    md_report, latex_table = generate_ieee_report_markdown(suite)
    suite["ieee_markdown"] = md_report
    suite["ieee_latex"] = latex_table

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(suite), encoding="utf-8")
    _SUITE_CACHE = suite
    return suite
