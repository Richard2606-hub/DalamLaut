"""Classical 3D ocean reconstruction baselines (Proposal Section 6.2):
1. Climatology + Anomaly Persistence
2. Optimal Interpolation (OI) with tuned 3D Gaussian covariance & analytical error variance
3. DINEOF-style iterative truncated-EOF reconstruction (Beckers & Rixen, 2003)
"""

import time
from typing import Optional
import numpy as np
from scipy.ndimage import gaussian_filter

from ..config import DEPTH_LEVELS, DX_KM, DY_KM, GRID_NX, GRID_NY, N_DEPTH
from ..ocean_data import OceanState
from ..osse import OSSEObservation
from . import AssimilationResult


def run_climatology_persistence(
    state: OceanState,
    obs: OSSEObservation,
    prev_state: Optional[OceanState] = None,
) -> AssimilationResult:
    """Baseline 1: Seasonal climatology + damped anomaly persistence."""
    t0 = time.perf_counter()

    if prev_state is not None:
        # 5-day damped anomaly persistence (typical tropical decorrelation tau ~ 10 days)
        prev_anom = (prev_state.temp_3d - prev_state.clim_mean_3d) * 0.45
        # Smooth out unresolved small scales
        anom = np.stack([gaussian_filter(prev_anom[k], sigma=2.2) for k in range(N_DEPTH)], axis=0)
    else:
        # Estimate basin-mean surface anomaly from available clear-sky SST and propagate downward
        if np.any(obs.sst_mask):
            mean_sst_anom = float(np.mean(obs.sst_anom_obs[obs.sst_mask]))
        else:
            mean_sst_anom = 0.0
        decay = np.exp(-DEPTH_LEVELS / 110.0)[:, None, None]
        anom = (0.55 * mean_sst_anom * decay * np.ones((1, GRID_NY, GRID_NX), dtype=np.float32)).astype(np.float32)

    mean_temp = np.where(state.ocean_mask[None, :, :], state.clim_mean_3d + anom, state.clim_mean_3d).astype(np.float32)
    # Fixed climatological spread
    clim_std = (0.75 * np.exp(-DEPTH_LEVELS / 260.0) + 0.15)[:, None, None] * np.ones((1, GRID_NY, GRID_NX), dtype=np.float32)
    elapsed = time.perf_counter() - t0

    return AssimilationResult(
        method_id="climatology_persistence",
        method_name="Climatology + Persistence",
        mean_temp_3d=mean_temp,
        std_temp_3d=clim_std,
        samples_temp_3d=mean_temp[None, ...],
        compute_time_sec=round(elapsed, 4),
        estimated_gpu_sec=round(max(elapsed, 0.01), 3),
        metadata={"deterministic": True},
    )


def run_optimal_interpolation(
    state: OceanState,
    obs: OSSEObservation,
    corr_len_km: float = 135.0,
    obs_noise_var: float = 0.18,
    bg_var_surface: float = 0.95,
) -> AssimilationResult:
    """Baseline 2a: 3D Optimal Interpolation (Gaussian covariance, tuned horizontal & vertical length scales)
    combining sparse Argo vertical profiles, clear-sky SST, and steric SSH correlation.
    """
    t0 = time.perf_counter()

    yy, xx = np.meshgrid(np.arange(GRID_NY) * DY_KM, np.arange(GRID_NX) * DX_KM, indexing="ij")
    grid_pts = np.stack([yy.ravel(), xx.ravel()], axis=1)  # (N_grid, 2)
    n_grid = GRID_NY * GRID_NX

    # 1. Surface SST OI on subsampled clear-sky points + Argo surface points
    sst_idx = np.argwhere(obs.sst_mask)
    # Subsample clear SST slightly for fast exact Cholesky solve (every 2nd pixel if >140)
    if len(sst_idx) > 140:
        step = max(1, len(sst_idx) // 140)
        sst_idx = sst_idx[::step]

    sst_anom_oi = np.zeros((GRID_NY, GRID_NX), dtype=np.float32)
    sst_var_oi = np.full((GRID_NY, GRID_NX), bg_var_surface, dtype=np.float32)

    if len(sst_idx) > 0:
        obs_pts = np.stack([sst_idx[:, 0] * DY_KM, sst_idx[:, 1] * DX_KM], axis=1)
        y_obs = obs.sst_anom_obs[sst_idx[:, 0], sst_idx[:, 1]]
        r_diag = np.maximum(obs.sst_true_sigma[sst_idx[:, 0], sst_idx[:, 1]] ** 2, 0.04)

        d_oo = np.sum((obs_pts[:, None, :] - obs_pts[None, :, :]) ** 2, axis=-1)
        c_oo = bg_var_surface * np.exp(-0.5 * d_oo / (corr_len_km ** 2))
        a_mat = c_oo + np.diag(r_diag + 0.05)

        d_go = np.sum((grid_pts[:, None, :] - obs_pts[None, :, :]) ** 2, axis=-1)
        c_go = bg_var_surface * np.exp(-0.5 * d_go / (corr_len_km ** 2))

        weights = np.linalg.solve(a_mat, y_obs)
        sst_anom_oi = (c_go @ weights).reshape(GRID_NY, GRID_NX).astype(np.float32)
        v_mat = np.linalg.solve(a_mat, c_go.T)
        sst_var_oi = np.clip(bg_var_surface - np.sum(c_go * v_mat.T, axis=1), 0.04, bg_var_surface).reshape(GRID_NY, GRID_NX)

    # 2. Subsurface 3D OI from sparse Argo profiles + surface SST/SSH projection
    argo_coords = np.argwhere(obs.argo_mask)
    anom_3d = np.zeros((N_DEPTH, GRID_NY, GRID_NX), dtype=np.float32)
    std_3d = np.zeros((N_DEPTH, GRID_NY, GRID_NX), dtype=np.float32)

    # Steric SSH linear regression proxy for subsurface heat content
    ssh_smooth = gaussian_filter(obs.ssh_obs, sigma=1.2)

    if len(argo_coords) > 0:
        argo_pts = np.stack([argo_coords[:, 0] * DY_KM, argo_coords[:, 1] * DX_KM], axis=1)
        d_aa = np.sum((argo_pts[:, None, :] - argo_pts[None, :, :]) ** 2, axis=-1)
        d_ga = np.sum((grid_pts[:, None, :] - argo_pts[None, :, :]) ** 2, axis=-1)
    else:
        d_aa = None
        d_ga = None

    for k, z_m in enumerate(DEPTH_LEVELS):
        # Vertical background variance peaks near thermocline
        bg_var_k = float(bg_var_surface * (0.45 * np.exp(-z_m / 240.0) + 0.85 * np.exp(-(((z_m - 105.0) / 70.0) ** 2)) + 0.08))
        # Prior background from SST + SSH correlation (classic ARMOR3D-like linear projection)
        sst_weight = float(np.exp(-z_m / 55.0))
        ssh_weight = float(7.5 * np.exp(-(((z_m - 95.0) / 85.0) ** 2)) + 2.0 * np.exp(-z_m / 220.0))
        prior_k = sst_weight * sst_anom_oi + ssh_weight * ssh_smooth

        if d_aa is not None and len(argo_coords) > 0:
            # Slightly larger correlation scale in subsurface
            len_k = corr_len_km * (1.0 + 0.25 * min(z_m / 300.0, 1.0))
            c_aa = bg_var_k * np.exp(-0.5 * d_aa / (len_k ** 2))
            r_argo = obs_noise_var + 0.06
            a_k = c_aa + r_argo * np.eye(len(argo_coords))
            c_ga = bg_var_k * np.exp(-0.5 * d_ga / (len_k ** 2))

            y_argo = obs.argo_grid_anom[k, argo_coords[:, 0], argo_coords[:, 1]]
            innov = y_argo - prior_k[argo_coords[:, 0], argo_coords[:, 1]]
            w_k = np.linalg.solve(a_k, innov)
            anom_k = prior_k + (c_ga @ w_k).reshape(GRID_NY, GRID_NX)

            v_k = np.linalg.solve(a_k, c_ga.T)
            post_var_k = np.clip(bg_var_k - np.sum(c_ga * v_k.T, axis=1), 0.03, bg_var_k).reshape(GRID_NY, GRID_NX)
            # Blend SST uncertainty reduction near surface
            if z_m <= 30.0:
                post_var_k = np.minimum(post_var_k, sst_var_oi + 0.08 * (z_m / 30.0))
            std_k = np.sqrt(post_var_k)
        else:
            anom_k = prior_k
            std_k = np.sqrt(np.full((GRID_NY, GRID_NX), bg_var_k, dtype=np.float32))

        anom_3d[k] = anom_k.astype(np.float32)
        std_3d[k] = std_k.astype(np.float32)

    mean_temp = np.where(state.ocean_mask[None, :, :], state.clim_mean_3d + anom_3d, state.clim_mean_3d).astype(np.float32)
    elapsed = time.perf_counter() - t0

    return AssimilationResult(
        method_id="oi",
        method_name="Optimal Interpolation (OI)",
        mean_temp_3d=mean_temp,
        std_temp_3d=std_3d,
        samples_temp_3d=mean_temp[None, ...],
        compute_time_sec=round(elapsed, 4),
        estimated_gpu_sec=round(max(elapsed * 0.8, 0.04), 3),
        metadata={"corr_len_km": corr_len_km, "deterministic": False, "gaussian_posterior": True},
    )


class DINEOFReconstructor:
    """Baseline 2b: DINEOF (Data Interpolating Empirical Orthogonal Functions,
    Beckers & Rixen, 2003). Learns truncated 3D EOF basis from training states
    and iteratively fills sparse Argo + cloudy SST + SSH gaps.
    """

    def __init__(self, n_modes: int = 10):
        self.n_modes = n_modes
        self.mean_vec: Optional[np.ndarray] = None
        self.eof_basis: Optional[np.ndarray] = None  # (n_modes, D_flat)

    def fit(self, train_anoms: np.ndarray, train_sshs: np.ndarray) -> "DINEOFReconstructor":
        n = train_anoms.shape[0]
        # Stack temperature anomaly + scaled SSH (scale 12.0 so meters match °C variance)
        flat_t = train_anoms.reshape(n, -1)
        flat_s = (train_sshs * 12.0).reshape(n, -1)
        x = np.concatenate([flat_t, flat_s], axis=1).astype(np.float64)
        self.mean_vec = np.mean(x, axis=0)
        xc = x - self.mean_vec[None, :]
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        k = min(self.n_modes, vt.shape[0])
        self.eof_basis = vt[:k].astype(np.float32)
        self.mean_vec = self.mean_vec.astype(np.float32)
        return self

    def reconstruct(self, state: OceanState, obs: OSSEObservation, n_iter: int = 12) -> AssimilationResult:
        t0 = time.perf_counter()
        assert self.eof_basis is not None and self.mean_vec is not None

        n_t = N_DEPTH * GRID_NY * GRID_NX
        n_s = GRID_NY * GRID_NX

        # Assemble observation mask & values in joint [T_anom, 12*SSH] vector
        mask_t = np.zeros((N_DEPTH, GRID_NY, GRID_NX), dtype=bool)
        val_t = np.zeros((N_DEPTH, GRID_NY, GRID_NX), dtype=np.float32)

        # Clear-sky SST at z=0
        mask_t[0] = obs.sst_mask
        val_t[0] = np.where(obs.sst_mask, obs.sst_anom_obs, 0.0)

        # Argo full vertical profiles
        mask_t[:, obs.argo_mask] = True
        val_t[:, obs.argo_mask] = obs.argo_grid_anom[:, obs.argo_mask]

        mask_s = obs.ssh_mask.copy()
        val_s = np.where(mask_s, obs.ssh_obs * 12.0, 0.0).astype(np.float32)

        obs_mask = np.concatenate([mask_t.ravel(), mask_s.ravel()])
        obs_vals = np.concatenate([val_t.ravel(), val_s.ravel()])

        # Initialize missing cells with mean_vec, observed cells with obs_vals
        x_cur = self.mean_vec.copy()
        x_cur[obs_mask] = obs_vals[obs_mask]

        # Iterative DINEOF projection onto truncated EOF subspace
        basis = self.eof_basis  # (K, D)
        for _ in range(n_iter):
            coeffs = basis @ (x_cur - self.mean_vec)
            x_proj = self.mean_vec + basis.T @ coeffs
            # Soft observation blend to resist observation noise
            x_cur = x_proj.copy()
            x_cur[obs_mask] = 0.78 * obs_vals[obs_mask] + 0.22 * x_proj[obs_mask]

        anom_3d = x_cur[:n_t].reshape(N_DEPTH, GRID_NY, GRID_NX).astype(np.float32)
        mean_temp = np.where(state.ocean_mask[None, :, :], state.clim_mean_3d + anom_3d, state.clim_mean_3d).astype(np.float32)

        # Heuristic residual spread (DINEOF is deterministic, assign nominal error scale)
        std_3d = (0.58 * np.exp(-DEPTH_LEVELS / 260.0) + 0.12)[:, None, None] * (
            0.6 + 0.5 * np.tanh(obs.dist_to_argo_km / 140.0)
        )[None, :, :]
        elapsed = time.perf_counter() - t0

        return AssimilationResult(
            method_id="dineof",
            method_name="DINEOF (EOF Gap-Filling)",
            mean_temp_3d=mean_temp,
            std_temp_3d=std_3d.astype(np.float32),
            samples_temp_3d=mean_temp[None, ...],
            compute_time_sec=round(elapsed, 4),
            estimated_gpu_sec=round(max(elapsed, 0.03), 3),
            metadata={"n_modes": self.n_modes, "n_iter": n_iter, "deterministic": True},
        )
