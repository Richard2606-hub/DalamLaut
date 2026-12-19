"""Observing-System Simulation Experiment (OSSE) observation generator (Proposal Section 6.1):
- Cloud-gapped satellite infrared SST with spatially correlated clouds (20-80% cloud fraction)
  and heteroscedastic edge noise near cloud boundaries.
- Altimetry SSH/SLA with realistic along-track/gridded measurement noise.
- Sparse Argo vertical temperature profiles with configurable sparsity dial (25%, 50%, 100%, 200%)
  and eddy-gradient representativeness error.
- Real-data / E7 20% Argo float withholding splitter.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .config import DEPTH_LEVELS, DX_KM, DY_KM, GRID_NX, GRID_NY, N_DEPTH
from .ocean_data import OceanState


@dataclass
class OSSEObservation:
    sst_obs: np.ndarray            # (Y, X) observed SST (°C), NaN where cloudy/land
    sst_anom_obs: np.ndarray       # (Y, X) observed SST anomaly (°C), 0 where missing
    sst_mask: np.ndarray           # (Y, X) bool True where clear-sky ocean SST observed
    cloud_mask: np.ndarray         # (Y, X) bool True where cloud obscures ocean
    dist_to_cloud_km: np.ndarray   # (Y, X) distance to nearest cloud edge (km)
    sst_true_sigma: np.ndarray     # (Y, X) true heteroscedastic SST error std (°C)

    ssh_obs: np.ndarray            # (Y, X) observed SSH anomaly (m)
    ssh_mask: np.ndarray           # (Y, X) bool
    ssh_true_sigma: np.ndarray     # (Y, X) SSH error std (m)

    argo_profiles: List[Dict[str, object]]  # Each: float_id, iy, ix, lat, lon, temps (Z,), anoms (Z,), sigma (Z,)
    argo_mask: np.ndarray          # (Y, X) bool True at Argo profile cells
    argo_grid_anom: np.ndarray     # (Z, Y, X) gridded sparse Argo temp anomaly (0 where absent)
    argo_true_sigma: np.ndarray    # (Z, Y, X) true Argo error std (instrument + representativeness)
    dist_to_argo_km: np.ndarray    # (Y, X) distance to nearest assimilated Argo float (km)

    cloud_fraction_actual: float
    argo_sparsity_pct: float
    n_argo_floats: int


def generate_cloud_mask(
    ocean_mask: np.ndarray,
    cloud_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a spatially correlated satellite cloud mask matching target cloud_fraction
    over ocean cells (simulating CMEMS L3 / OSTIA tropical convective clouds).
    """
    cloud_fraction = float(np.clip(cloud_fraction, 0.0, 0.95))
    raw = rng.standard_normal((GRID_NY, GRID_NX))
    smooth_large = gaussian_filter(raw, sigma=3.0)
    smooth_med = gaussian_filter(rng.standard_normal((GRID_NY, GRID_NX)), sigma=1.4)
    cloud_field = 0.72 * smooth_large + 0.28 * smooth_med

    ocean_vals = cloud_field[ocean_mask]
    if ocean_vals.size == 0 or cloud_fraction <= 0.0:
        return np.zeros((GRID_NY, GRID_NX), dtype=bool)
    if cloud_fraction >= 0.95:
        return ocean_mask.copy()

    thresh = float(np.quantile(ocean_vals, 1.0 - cloud_fraction))
    cloud_mask = (cloud_field >= thresh) & ocean_mask
    return cloud_mask


def simulate_osse_observations(
    state: OceanState,
    argo_sparsity_pct: float = 100.0,
    cloud_fraction: float = 0.60,
    seed: int = 123,
    custom_argo_profiles: Optional[List[Dict[str, object]]] = None,
) -> OSSEObservation:
    """Simulate realistic sparse Argo + cloud-gapped SST + noisy SSH observations from truth state."""
    rng = np.random.default_rng(seed)
    ocean_mask = state.ocean_mask
    temp_anom_true = state.temp_3d - state.clim_mean_3d

    # 1. Cloud-gapped infrared satellite SST with heteroscedastic cloud-edge noise
    cloud_mask = generate_cloud_mask(ocean_mask, cloud_fraction, rng)
    sst_mask = ocean_mask & (~cloud_mask)

    # Distance from each clear pixel to nearest cloud pixel (in km)
    if np.any(cloud_mask):
        dist_cloud_cells = distance_transform_edt(~cloud_mask)
    else:
        dist_cloud_cells = np.full((GRID_NY, GRID_NX), 10.0)
    dist_to_cloud_km = (dist_cloud_cells * DX_KM).astype(np.float32)

    # Heteroscedastic SST noise: 0.16°C clear sky -> +0.42°C right next to cloud edges!
    sst_true_sigma = (0.16 + 0.42 * np.exp(-dist_to_cloud_km / 38.0)).astype(np.float32)
    sst_noise = rng.normal(0.0, sst_true_sigma).astype(np.float32)

    sst_obs_full = state.temp_3d[0] + sst_noise
    sst_obs = np.where(sst_mask, sst_obs_full, np.nan).astype(np.float32)
    sst_anom_obs = np.where(sst_mask, temp_anom_true[0] + sst_noise, 0.0).astype(np.float32)

    # 2. Altimetry SSH/SLA (cloudy-sky resilient radar altimeter with along-track/gridded noise)
    ssh_mask = ocean_mask.copy()
    ssh_true_sigma = (0.022 + 0.015 * state.eddy_kinetic_proxy).astype(np.float32)
    ssh_obs = np.where(
        ssh_mask,
        state.ssh_anom + rng.normal(0.0, ssh_true_sigma).astype(np.float32),
        0.0,
    ).astype(np.float32)

    # 3. Sparse Argo vertical profiles (100% ~ 1 profile per 3°x3° per 10 days -> ~6 floats on 6.5°x6.5° tile)
    argo_mask = np.zeros((GRID_NY, GRID_NX), dtype=bool)
    argo_grid_anom = np.zeros((N_DEPTH, GRID_NY, GRID_NX), dtype=np.float32)
    argo_true_sigma = np.full((N_DEPTH, GRID_NY, GRID_NX), 0.15, dtype=np.float32)
    argo_profiles: List[Dict[str, object]] = []

    if custom_argo_profiles is not None:
        for prof in custom_argo_profiles:
            iy = int(np.clip(prof["iy"], 0, GRID_NY - 1))
            ix = int(np.clip(prof["ix"], 0, GRID_NX - 1))
            if not ocean_mask[iy, ix]:
                continue
            temps = np.asarray(prof["temps"], dtype=np.float32)
            anoms = (temps - state.clim_mean_3d[:, iy, ix]).astype(np.float32)
            rep_sigma = (
                0.08 + 0.28 * state.eddy_kinetic_proxy[iy, ix] * np.exp(-DEPTH_LEVELS / 240.0)
            ).astype(np.float32)
            argo_mask[iy, ix] = True
            argo_grid_anom[:, iy, ix] = anoms
            argo_true_sigma[:, iy, ix] = rep_sigma
            argo_profiles.append(
                {
                    "float_id": str(prof["float_id"]),
                    "iy": iy,
                    "ix": ix,
                    "lat": float(state.lats[iy]),
                    "lon": float(state.lons[ix]),
                    "temps": temps,
                    "anoms": anoms,
                    "sigma": rep_sigma,
                }
            )
    else:
        base_floats = 6.0  # ~1 float per 3°x3° per 10 days on 6.5°x6.5° SEA domain
        n_floats = max(1, int(round(base_floats * (argo_sparsity_pct / 100.0))))
        ocean_coords = np.argwhere(ocean_mask)
        n_floats = min(n_floats, len(ocean_coords))

        # Slightly dispersed realistic float positions (avoid piling all floats in one pixel)
        chosen: List[Tuple[int, int]] = []
        perm = rng.permutation(len(ocean_coords))
        min_sep_cells = max(1.5, 4.5 - 0.15 * n_floats)
        for idx in perm:
            iy, ix = int(ocean_coords[idx, 0]), int(ocean_coords[idx, 1])
            if all(np.hypot(iy - cy, ix - cx) >= min_sep_cells for cy, cx in chosen):
                chosen.append((iy, ix))
            if len(chosen) >= n_floats:
                break
        # Fill remaining if strict separation couldn't place all
        if len(chosen) < n_floats:
            for idx in perm:
                pt = (int(ocean_coords[idx, 0]), int(ocean_coords[idx, 1]))
                if pt not in chosen:
                    chosen.append(pt)
                if len(chosen) >= n_floats:
                    break

        for k_idx, (iy, ix) in enumerate(chosen):
            # Instrument noise (~0.04°C) + eddy representativeness error (larger in eddy fronts!)
            rep_sigma = (
                0.05 + 0.30 * state.eddy_kinetic_proxy[iy, ix] * np.exp(-DEPTH_LEVELS / 220.0)
            ).astype(np.float32)
            noise_prof = rng.normal(0.0, rep_sigma).astype(np.float32)
            obs_t = (state.temp_3d[:, iy, ix] + noise_prof).astype(np.float32)
            obs_a = (temp_anom_true[:, iy, ix] + noise_prof).astype(np.float32)
            argo_mask[iy, ix] = True
            argo_grid_anom[:, iy, ix] = obs_a
            argo_true_sigma[:, iy, ix] = rep_sigma
            argo_profiles.append(
                {
                    "float_id": f"WMO-{5904100 + seed % 500 + k_idx}",
                    "iy": iy,
                    "ix": ix,
                    "lat": round(float(state.lats[iy]), 3),
                    "lon": round(float(state.lons[ix]), 3),
                    "temps": obs_t,
                    "anoms": obs_a,
                    "sigma": rep_sigma,
                }
            )

    if np.any(argo_mask):
        dist_to_argo_km = (distance_transform_edt(~argo_mask) * DX_KM).astype(np.float32)
    else:
        dist_to_argo_km = np.full((GRID_NY, GRID_NX), 500.0, dtype=np.float32)

    actual_cf = float(np.sum(cloud_mask) / max(float(np.sum(ocean_mask)), 1.0))

    return OSSEObservation(
        sst_obs=sst_obs,
        sst_anom_obs=sst_anom_obs,
        sst_mask=sst_mask,
        cloud_mask=cloud_mask,
        dist_to_cloud_km=dist_to_cloud_km,
        sst_true_sigma=sst_true_sigma,
        ssh_obs=ssh_obs,
        ssh_mask=ssh_mask,
        ssh_true_sigma=ssh_true_sigma,
        argo_profiles=argo_profiles,
        argo_mask=argo_mask,
        argo_grid_anom=argo_grid_anom,
        argo_true_sigma=argo_true_sigma,
        dist_to_argo_km=dist_to_argo_km,
        cloud_fraction_actual=round(actual_cf, 3),
        argo_sparsity_pct=float(argo_sparsity_pct),
        n_argo_floats=len(argo_profiles),
    )


def split_withheld_argo(
    obs: OSSEObservation,
    withhold_fraction: float = 0.20,
    seed: int = 77,
) -> Tuple[OSSEObservation, List[Dict[str, object]]]:
    """Experiment E7: Withhold 20% of real/simulated Argo floats for independent
    profile-level validation, returning (assimilated_obs, withheld_profiles).
    """
    n_total = len(obs.argo_profiles)
    if n_total < 2:
        return obs, []

    rng = np.random.default_rng(seed)
    n_hold = max(1, int(round(n_total * withhold_fraction)))
    perm = rng.permutation(n_total)
    hold_indices = set(int(i) for i in perm[:n_hold])

    kept = [p for i, p in enumerate(obs.argo_profiles) if i not in hold_indices]
    withheld = [p for i, p in enumerate(obs.argo_profiles) if i in hold_indices]

    argo_mask = np.zeros((GRID_NY, GRID_NX), dtype=bool)
    argo_grid_anom = np.zeros((N_DEPTH, GRID_NY, GRID_NX), dtype=np.float32)
    argo_true_sigma = np.full((N_DEPTH, GRID_NY, GRID_NX), 0.15, dtype=np.float32)

    for p in kept:
        iy, ix = int(p["iy"]), int(p["ix"])
        argo_mask[iy, ix] = True
        argo_grid_anom[:, iy, ix] = np.asarray(p["anoms"], dtype=np.float32)
        argo_true_sigma[:, iy, ix] = np.asarray(p["sigma"], dtype=np.float32)

    dist_to_argo_km = (
        distance_transform_edt(~argo_mask) * DX_KM
        if np.any(argo_mask)
        else np.full((GRID_NY, GRID_NX), 500.0)
    ).astype(np.float32)

    assimilated = OSSEObservation(
        sst_obs=obs.sst_obs,
        sst_anom_obs=obs.sst_anom_obs,
        sst_mask=obs.sst_mask,
        cloud_mask=obs.cloud_mask,
        dist_to_cloud_km=obs.dist_to_cloud_km,
        sst_true_sigma=obs.sst_true_sigma,
        ssh_obs=obs.ssh_obs,
        ssh_mask=obs.ssh_mask,
        ssh_true_sigma=obs.ssh_true_sigma,
        argo_profiles=kept,
        argo_mask=argo_mask,
        argo_grid_anom=argo_grid_anom,
        argo_true_sigma=argo_true_sigma,
        dist_to_argo_km=dist_to_argo_km,
        cloud_fraction_actual=obs.cloud_fraction_actual,
        argo_sparsity_pct=obs.argo_sparsity_pct * (len(kept) / max(n_total, 1)),
        n_argo_floats=len(kept),
    )
    return assimilated, withheld
