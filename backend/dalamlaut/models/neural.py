"""PyTorch Deep Learning Regression & Uncertainty Baselines (Proposal Section 6.2):
3. 3D U-Net Regression (surface SST/SSH + gridded Argo + masks -> 3D temperature)
4. ConvLSTM / Temporal U-Net (assimilates multi-day observation history)
5. 4DVarNet-style Learned Variational Assimilation (Fablet et al., 2021)
6. U-Net Deep Ensemble (5 seeds) and MC Dropout for uncertainty quantification
"""

import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DEPTH_LEVELS, GRID_NX, GRID_NY, N_DEPTH
from ..ocean_data import OceanState
from ..osse import OSSEObservation
from . import AssimilationResult


from scipy.ndimage import gaussian_filter


def build_background_prior_3d(obs: OSSEObservation) -> np.ndarray:
    """Fast multi-scale physics-informed gridded prior from sparse Argo, clear-sky SST, and SSH
    used as structured input context for neural assimilators (standard in ocean DL like 4DVarNet/U-Net).
    """
    # 1. Smoothly interpolate clear-sky SST
    w_sst = gaussian_filter(obs.sst_mask.astype(np.float32), sigma=2.6)
    sst_interp = gaussian_filter(obs.sst_anom_obs * obs.sst_mask.astype(np.float32), sigma=2.6) / (w_sst + 0.08)

    # 2. Steric SSH subsurface proxy
    ssh_smooth = gaussian_filter(obs.ssh_obs, sigma=1.1)

    # 3. Kernel-interpolated Argo innovations
    w_argo = gaussian_filter(obs.argo_mask.astype(np.float32), sigma=3.2)
    prior = np.zeros((N_DEPTH, GRID_NY, GRID_NX), dtype=np.float32)
    for k, z_m in enumerate(DEPTH_LEVELS):
        sst_w = float(np.exp(-z_m / 60.0))
        ssh_w = float(9.0 * np.exp(-(((z_m - 85.0) / 78.0) ** 2)) + 2.4 * np.exp(-z_m / 200.0))
        bg_k = 0.72 * sst_w * sst_interp + ssh_w * ssh_smooth
        if np.any(obs.argo_mask):
            innov = (obs.argo_grid_anom[k] - bg_k) * obs.argo_mask.astype(np.float32)
            num = gaussian_filter(innov, sigma=3.2)
            bg_k = bg_k + num / (w_argo + 0.06)
        prior[k] = bg_k.astype(np.float32)
    return prior


def build_obs_input_tensor(state: OceanState, obs: OSSEObservation) -> torch.Tensor:
    """Build multi-channel observation tensor (C=27, Y, X) combining kernel-gridded sparse Argo/SST/SSH
    prior (20 ch), raw clear-sky SST, masks, SSH, distance-to-Argo, distance-to-cloud, and season.
    """
    bg_3d = build_background_prior_3d(obs)                             # 20
    sst_a = obs.sst_anom_obs[None, :, :]                               # 1
    sst_m = obs.sst_mask.astype(np.float32)[None, :, :]                # 1
    ssh_a = (obs.ssh_obs * 10.0)[None, :, :]                           # 1
    argo_m = obs.argo_mask.astype(np.float32)[None, :, :]              # 1
    dist_a = np.tanh(obs.dist_to_argo_km / 180.0)[None, :, :]          # 1
    dist_c = np.tanh(obs.dist_to_cloud_km / 100.0)[None, :, :]         # 1
    doy_s = np.full((1, GRID_NY, GRID_NX), np.sin(2.0 * np.pi * state.day_of_year / 365.25), dtype=np.float32)

    feats = np.concatenate([bg_3d, sst_a, sst_m, ssh_a, argo_m, dist_a, dist_c, doy_s], axis=0)
    return torch.from_numpy(feats.astype(np.float32))


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        g = _gn_groups(out_ch)
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(g, out_ch),
                nn.SiLU(),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OceanUNet(nn.Module):
    """Multi-scale U-Net mapping sparse observations to 3D ocean temperature anomaly (20, 24, 24)."""

    def __init__(self, in_ch: int = 27, out_ch: int = N_DEPTH, base_ch: int = 32, dropout: float = 0.12):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base_ch, dropout=dropout)
        self.enc2 = DoubleConv(base_ch, base_ch * 2, dropout=dropout)
        self.bottleneck = DoubleConv(base_ch * 2, base_ch * 2, dropout=dropout)
        self.dec2 = DoubleConv(base_ch * 4, base_ch, dropout=dropout)
        self.dec1 = DoubleConv(base_ch * 2, base_ch, dropout=0.0)
        self.head = nn.Conv2d(base_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bottleneck(F.avg_pool2d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        # Residual learning on top of the 20-channel smooth gridded prior x[:, :N_DEPTH]
        return x[:, :N_DEPTH] + self.head(d1)


class ConvGRUCell(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int):
        super().__init__()
        self.gates = nn.Conv2d(in_ch + hidden_ch, hidden_ch * 2, kernel_size=3, padding=1)
        self.cand = nn.Conv2d(in_ch + hidden_ch, hidden_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        xh = torch.cat([x, h], dim=1)
        z, r = torch.chunk(torch.sigmoid(self.gates(xh)), 2, dim=1)
        h_tilde = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * h_tilde


class OceanConvLSTM(nn.Module):
    """Temporal ConvGRU/ConvLSTM-style multi-day assimilator ingesting a sequence of
    daily sparse observation fields and outputting 3D ocean temperature anomalies.
    """

    def __init__(self, in_ch: int = 27, hidden_ch: int = 36, out_ch: int = N_DEPTH):
        super().__init__()
        self.stem = DoubleConv(in_ch, hidden_ch)
        self.cell = ConvGRUCell(hidden_ch, hidden_ch)
        self.refine = DoubleConv(hidden_ch, hidden_ch)
        self.head = nn.Conv2d(hidden_ch, out_ch, kernel_size=1)

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        """seq_x: (B, T, C, Y, X) -> output (B, Z, Y, X) for the final/target day."""
        b, t_len, _, ny, nx = seq_x.shape
        h = torch.zeros((b, self.head.in_channels, ny, nx), device=seq_x.device, dtype=seq_x.dtype)
        for t in range(t_len):
            feat = self.stem(seq_x[:, t])
            h = self.cell(feat, h)
        return seq_x[:, -1, :N_DEPTH] + self.head(self.refine(h))


class Ocean4DVarNet(nn.Module):
    """4DVarNet-style Learned Variational Assimilation (Fablet et al., 2021):
    Unrolls K variational gradient steps minimizing
      J(x) = ||H(x) - y||_R^2 + lambda * ||x - Phi_theta(x)||^2
    with a learned autoencoder prior Phi_theta and learned residual solver step.
    """

    def __init__(self, state_ch: int = N_DEPTH, hidden_ch: int = 32, n_iters: int = 4):
        super().__init__()
        self.n_iters = n_iters
        # Learned prior operator Phi_theta(x)
        self.prior_enc = nn.Sequential(
            nn.Conv2d(state_ch + 1, hidden_ch, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.prior_dec = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, state_ch, kernel_size=3, padding=1),
        )
        # Learned gradient descent solver update network
        self.solver_step = nn.Sequential(
            nn.Conv2d(state_ch * 2 + 2, hidden_ch, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, state_ch, kernel_size=3, padding=1),
        )
        self.init_proj = DoubleConv(27, state_ch)

    def prior_phi(self, x: torch.Tensor, ssh: torch.Tensor) -> torch.Tensor:
        h = self.prior_enc(torch.cat([x, ssh], dim=1))
        h_up = F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.prior_dec(h_up)

    def forward(
        self,
        obs_feats: torch.Tensor,
        sst_obs: torch.Tensor,
        sst_mask: torch.Tensor,
        argo_obs: torch.Tensor,
        argo_mask: torch.Tensor,
        ssh_obs: torch.Tensor,
    ) -> torch.Tensor:
        x = obs_feats[:, :N_DEPTH] + 0.35 * self.init_proj(obs_feats)
        for _ in range(self.n_iters):
            phi_x = self.prior_phi(x, ssh_obs)
            # Variational cost gradient components: prior residual + observation innovations
            grad_prior = x - phi_x
            innov = torch.zeros_like(x)
            innov[:, 0:1] = (x[:, 0:1] - sst_obs) * sst_mask
            innov = innov + (x - argo_obs) * argo_mask
            step_in = torch.cat([grad_prior, innov, sst_mask, argo_mask], dim=1)
            x = x - 0.25 * self.solver_step(step_in)
        return x


def run_unet_inference(
    model: OceanUNet,
    state: OceanState,
    obs: OSSEObservation,
    method_id: str = "unet",
    method_name: str = "3D U-Net Regression",
) -> AssimilationResult:
    t0 = time.perf_counter()
    model.eval()
    x_in = build_obs_input_tensor(state, obs).unsqueeze(0)
    with torch.no_grad():
        anom = model(x_in).squeeze(0).numpy().astype(np.float32)

    mean_temp = np.where(state.ocean_mask[None, :, :], state.clim_mean_3d + anom, state.clim_mean_3d).astype(np.float32)
    # Deterministic nominal uncertainty fallback
    std_3d = (0.38 * np.exp(-DEPTH_LEVELS / 260.0) + 0.08)[:, None, None] * np.ones((1, GRID_NY, GRID_NX), dtype=np.float32)
    elapsed = time.perf_counter() - t0
    return AssimilationResult(
        method_id=method_id,
        method_name=method_name,
        mean_temp_3d=mean_temp,
        std_temp_3d=std_3d,
        samples_temp_3d=mean_temp[None, ...],
        compute_time_sec=round(elapsed, 4),
        estimated_gpu_sec=round(max(elapsed * 0.15, 0.015), 3),
        metadata={"deterministic": True},
    )


def run_mc_dropout_inference(
    model: OceanUNet,
    state: OceanState,
    obs: OSSEObservation,
    n_samples: int = 20,
    seed: int = 42,
) -> AssimilationResult:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model.eval()
    # Enable Dropout2d layers during inference for MC Dropout
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()

    x_in = build_obs_input_tensor(state, obs).unsqueeze(0).repeat(n_samples, 1, 1, 1)
    with torch.no_grad():
        anoms = model(x_in).numpy().astype(np.float32)  # (M, Z, Y, X)

    samples = np.where(state.ocean_mask[None, None, :, :], state.clim_mean_3d[None, ...] + anoms, state.clim_mean_3d[None, ...]).astype(np.float32)
    mean_temp = np.mean(samples, axis=0).astype(np.float32)
    std_temp = np.std(samples, axis=0).astype(np.float32)
    model.eval()
    elapsed = time.perf_counter() - t0

    return AssimilationResult(
        method_id="mc_dropout",
        method_name="U-Net + MC Dropout",
        mean_temp_3d=mean_temp,
        std_temp_3d=std_temp,
        samples_temp_3d=samples,
        compute_time_sec=round(elapsed, 4),
        estimated_gpu_sec=round(max(elapsed * 0.2, 0.08), 3),
        metadata={"n_samples": n_samples, "deterministic": False},
    )


def run_deep_ensemble_inference(
    models: List[OceanUNet],
    state: OceanState,
    obs: OSSEObservation,
) -> AssimilationResult:
    t0 = time.perf_counter()
    x_in = build_obs_input_tensor(state, obs).unsqueeze(0)
    preds = []
    with torch.no_grad():
        for m in models:
            m.eval()
            anom = m(x_in).squeeze(0).numpy().astype(np.float32)
            t3d = np.where(state.ocean_mask[None, :, :], state.clim_mean_3d + anom, state.clim_mean_3d)
            preds.append(t3d)

    samples = np.stack(preds, axis=0).astype(np.float32)
    mean_temp = np.mean(samples, axis=0).astype(np.float32)
    std_temp = np.std(samples, axis=0).astype(np.float32)
    elapsed = time.perf_counter() - t0

    return AssimilationResult(
        method_id="unet_ensemble",
        method_name="U-Net Deep Ensemble (5 seeds)",
        mean_temp_3d=mean_temp,
        std_temp_3d=std_temp,
        samples_temp_3d=samples,
        compute_time_sec=round(elapsed, 4),
        estimated_gpu_sec=round(max(elapsed * 0.2, 0.075), 3),
        metadata={"n_seeds": len(models), "deterministic": False},
    )


def run_convlstm_inference(
    model: OceanConvLSTM,
    states_seq: List[OceanState],
    obs_seq: List[OSSEObservation],
) -> AssimilationResult:
    t0 = time.perf_counter()
    model.eval()
    target_state = states_seq[-1]
    seq_t = torch.stack([build_obs_input_tensor(s, o) for s, o in zip(states_seq, obs_seq)], dim=0).unsqueeze(0)
    with torch.no_grad():
        anom = model(seq_t).squeeze(0).numpy().astype(np.float32)

    mean_temp = np.where(target_state.ocean_mask[None, :, :], target_state.clim_mean_3d + anom, target_state.clim_mean_3d).astype(np.float32)
    std_3d = (0.35 * np.exp(-DEPTH_LEVELS / 260.0) + 0.08)[:, None, None] * np.ones((1, GRID_NY, GRID_NX), dtype=np.float32)
    elapsed = time.perf_counter() - t0
    return AssimilationResult(
        method_id="convlstm",
        method_name="ConvLSTM / Temporal U-Net",
        mean_temp_3d=mean_temp,
        std_temp_3d=std_3d,
        samples_temp_3d=mean_temp[None, ...],
        compute_time_sec=round(elapsed, 4),
        estimated_gpu_sec=round(max(elapsed * 0.2, 0.045), 3),
        metadata={"window_days": len(states_seq), "deterministic": True},
    )


def run_4dvarnet_inference(
    model: Ocean4DVarNet,
    state: OceanState,
    obs: OSSEObservation,
) -> AssimilationResult:
    t0 = time.perf_counter()
    model.eval()
    obs_feats = build_obs_input_tensor(state, obs).unsqueeze(0)
    sst_obs = torch.from_numpy(obs.sst_anom_obs[None, None, :, :].astype(np.float32))
    sst_mask = torch.from_numpy(obs.sst_mask[None, None, :, :].astype(np.float32))
    argo_obs = torch.from_numpy(obs.argo_grid_anom[None, :, :, :].astype(np.float32))
    argo_mask = torch.from_numpy(obs.argo_mask[None, None, :, :].astype(np.float32))
    ssh_obs = torch.from_numpy((obs.ssh_obs * 10.0)[None, None, :, :].astype(np.float32))

    with torch.no_grad():
        anom = model(obs_feats, sst_obs, sst_mask, argo_obs, argo_mask, ssh_obs).squeeze(0).numpy().astype(np.float32)

    mean_temp = np.where(state.ocean_mask[None, :, :], state.clim_mean_3d + anom, state.clim_mean_3d).astype(np.float32)
    std_3d = (0.34 * np.exp(-DEPTH_LEVELS / 260.0) + 0.08)[:, None, None] * np.ones((1, GRID_NY, GRID_NX), dtype=np.float32)
    elapsed = time.perf_counter() - t0
    return AssimilationResult(
        method_id="varnet4d",
        method_name="4DVarNet Variational DL",
        mean_temp_3d=mean_temp,
        std_temp_3d=std_3d,
        samples_temp_3d=mean_temp[None, ...],
        compute_time_sec=round(elapsed, 4),
        estimated_gpu_sec=round(max(elapsed * 0.25, 0.06), 3),
        metadata={"n_iters": model.n_iters, "deterministic": True},
    )
