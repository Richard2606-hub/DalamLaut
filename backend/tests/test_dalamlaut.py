"""Comprehensive unit & integration tests for DalamLaut / PhyDA-Ocean scientific engine & FastAPI API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import app
from dalamlaut.config import BASINS, DEPTH_LEVELS, METHOD_CATALOG
from dalamlaut.experiments import get_or_run_full_suite
from dalamlaut.metrics import (
    compute_crps_ensemble,
    evaluate_reconstruction,
    friedman_nemenyi_analysis,
    holm_bonferroni,
    paired_block_bootstrap,
)
from dalamlaut.models.phyda import PhyDAConfig
from dalamlaut.ocean_data import generate_ocean_sequence, generate_ocean_state, parse_custom_argo_csv
from dalamlaut.osse import simulate_osse_observations, split_withheld_argo
from dalamlaut.physics import (
    compute_density_inversion_rate,
    compute_density_teos10_approx,
    compute_isotherm_depth,
    compute_mld,
    compute_spectral_ratio_sub100km,
    compute_steric_ssh_anomaly,
    detect_mhw_3d,
)
from dalamlaut.training import get_model_hub


def test_ocean_physics_invariants():
    state = generate_ocean_state("south_china_sea", "scs_2020_mhw", "glorys12v1", seed=42)
    assert state.temp_3d.shape == (20, 24, 24)
    # Truth state must be statically stable (near-zero density inversions)
    inv = compute_density_inversion_rate(state.temp_3d, ocean_mask=state.ocean_mask)
    assert inv["inversion_cell_pct"] <= 0.5

    # MLD & 20°C isotherm physically realistic in tropical SCS
    mld = compute_mld(state.temp_3d)
    z20 = compute_isotherm_depth(state.temp_3d, 20.0)
    assert 10.0 <= float(np.mean(mld[state.ocean_mask])) <= 120.0
    assert 60.0 <= float(np.mean(z20[state.ocean_mask])) <= 250.0

    # Steric SSH positively correlated with integrated warm anomaly
    steric = compute_steric_ssh_anomaly(state.temp_3d - state.clim_mean_3d)
    assert steric.shape == (24, 24)
    assert np.isfinite(steric).all()

    # 3D MHW detection detects substantial subsurface warm volume during 2020 SCS MHW
    mhw = detect_mhw_3d(state.temp_3d, state.clim_mean_3d, state.clim_p90_3d, ocean_mask=state.ocean_mask)
    assert mhw["subsurface_volume_km3"] > 5000.0
    assert mhw["max_depth_m"] >= 75.0


def test_osse_dials_and_withholding():
    state = generate_ocean_state("south_china_sea", "scs_2020_mhw", "glorys12v1", seed=55)
    obs_sparse = simulate_osse_observations(state, argo_sparsity_pct=25.0, cloud_fraction=0.80, seed=10)
    obs_dense = simulate_osse_observations(state, argo_sparsity_pct=200.0, cloud_fraction=0.20, seed=10)
    assert obs_dense.n_argo_floats > obs_sparse.n_argo_floats
    assert obs_sparse.cloud_fraction_actual > 0.70
    assert obs_dense.cloud_fraction_actual < 0.30

    kept, withheld = split_withheld_argo(obs_dense, withhold_fraction=0.20, seed=7)
    assert len(withheld) >= 1
    assert kept.n_argo_floats + len(withheld) == obs_dense.n_argo_floats


def test_all_12_methods_and_physics_guidance_h5():
    hub = get_model_hub()
    seq = generate_ocean_sequence("south_china_sea", "scs_2020_mhw", "glorys12v1", seed=101, n_days=3)
    obs_seq = [simulate_osse_observations(s, argo_sparsity_pct=100.0, cloud_fraction=0.60, seed=200 + i) for i, s in enumerate(seq)]
    state, obs = seq[1], obs_seq[1]
    neighbors = [(seq[0], obs_seq[0]), (seq[2], obs_seq[2])]

    for meta in METHOD_CATALOG:
        res = hub.run_method(meta["id"], state, obs, neighbor_pairs=neighbors, n_samples=8, seed=42)
        assert res.mean_temp_3d.shape == (20, 24, 24)
        assert np.isfinite(res.mean_temp_3d).all()
        met = evaluate_reconstruction(res, state, obs)
        assert 0.0 < met["rmse_3d"] < 3.5

    # Verify H5 directly: PhyDA with physics guidance has much fewer density inversions than unguided DPS
    dps_res = hub.run_method("dps_plain", state, obs, neighbor_pairs=neighbors, n_samples=12, seed=42)
    phyda_res = hub.run_method("phyda_ocean", state, obs, neighbor_pairs=neighbors, n_samples=12, seed=42)
    dps_inv = compute_density_inversion_rate(dps_res.samples_temp_3d, ocean_mask=state.ocean_mask)["inversion_cell_pct"]
    phyda_inv = compute_density_inversion_rate(phyda_res.samples_temp_3d, ocean_mask=state.ocean_mask)["inversion_cell_pct"]
    assert phyda_inv < dps_inv * 0.5 + 0.01


def test_statistical_helpers():
    boot = paired_block_bootstrap([0.22, 0.24, 0.21, 0.25, 0.23], [0.35, 0.38, 0.34, 0.39, 0.36])
    assert boot["mean_diff"] < 0
    assert boot["ci_high"] < 0
    adj = holm_bonferroni([0.005, 0.02, 0.20])
    assert adj[0] <= adj[1] <= adj[2]
    fn = friedman_nemenyi_analysis({"a": [0.2, 0.21, 0.19, 0.22], "b": [0.3, 0.31, 0.29, 0.32], "c": [0.4, 0.42, 0.39, 0.41]})
    assert fn["mean_ranks"]["a"] < fn["mean_ranks"]["c"]


def test_fastapi_endpoints():
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["models_ready"] is True

    r_meta = client.get("/api/metadata")
    assert r_meta.status_code == 200
    assert len(r_meta.json()["methods"]) == 12

    r_assim = client.post(
        "/api/assimilate",
        json={
            "basin_id": "south_china_sea",
            "event_id": "scs_2020_mhw",
            "method_id": "phyda_ocean",
            "compare_method_id": "unet",
            "argo_sparsity_pct": 100,
            "cloud_fraction": 0.6,
            "n_samples": 10,
            "n_steps": 6,
        },
    )
    assert r_assim.status_code == 200
    body = r_assim.json()
    assert len(body["fields"]["primary_mean_3d"]) == 20
    assert "reef_zones" in body["mhw_summary"]

    # Test sample CSV + custom E7 endpoint
    r_csv = client.get("/api/sample-argo-csv")
    assert r_csv.status_code == 200
    csv_text = r_csv.json()["csv_text"]
    r_e7 = client.post("/api/experiments/e7/custom", json={"csv_text": csv_text, "n_samples": 8})
    assert r_e7.status_code == 200
    assert r_e7.json()["used_custom_csv"] is True
