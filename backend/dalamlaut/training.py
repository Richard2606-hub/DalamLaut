"""Self-contained fast PyTorch training pipeline & ModelHub for all 12 DalamLaut methods.

Trains on Western Pacific & Eastern Indian Ocean training boxes (pre-registered 1993-2014
equivalent split), calibrates split-conformal spread on validation states (2015-2017),
and persists checkpoints to `backend/checkpoints/dalamlaut_bundle.pt` for instant reload.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DEPTH_LEVELS, GRID_NX, GRID_NY, N_DEPTH
from .ocean_data import OceanState, generate_ocean_sequence, generate_ocean_state, generate_training_dataset
from .osse import OSSEObservation, simulate_osse_observations
from .models import AssimilationResult
from .models.classical import DINEOFReconstructor, run_climatology_persistence, run_optimal_interpolation
from .models.neural import (
    Ocean4DVarNet,
    OceanConvLSTM,
    OceanUNet,
    build_obs_input_tensor,
    run_4dvarnet_inference,
    run_convlstm_inference,
    run_deep_ensemble_inference,
    run_mc_dropout_inference,
    run_unet_inference,
)
from .models.phyda import (
    ConditionalDiffusionNet,
    EDMLatentDenoiser,
    ObsErrorNet,
    OceanLatentVAE,
    PhyDAConfig,
    PhyDAOceanAssimilator,
    run_conditional_diffusion,
)

CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "dalamlaut_bundle.pt"


def _build_training_pairs(n_samples: int = 56, seed: int = 2024):
    """Build paired (obs_feats, target_anom, sst_obs, sst_mask, argo_obs, argo_mask, ssh_obs,
    dist_cloud, local_grad, sst_true_sig, eke, argo_true_sig, cond_vec, state_obj, obs_obj)
    exclusively from the pre-registered training basins (western_pacific, indian_ocean).
    """
    rng = np.random.default_rng(seed)
    basins = ("western_pacific", "indian_ocean")
    events = ("scs_2020_mhw", "scs_2023_2024_mhw", "sulu_2019_mhw", "coral_2016_mhw", "normal_2021")

    obs_feats_list = []
    target_list = []
    sst_obs_list, sst_mask_list = [], []
    argo_obs_list, argo_mask_list = [], []
    ssh_obs_list = []
    cond_list = []
    sst_err_inputs, sst_err_targets = [], []
    argo_err_inputs, argo_err_targets = [], []
    seq_feats_list, seq_targets = [], []

    for i in range(n_samples):
        basin_id = basins[i % len(basins)]
        ev_id = events[i % len(events)]
        mhw_amp = float(rng.uniform(0.2, 2.8))
        day_off = int(rng.integers(-55, 55))
        state = generate_ocean_state(
            basin_id=basin_id,
            event_id=ev_id,
            model_source="glorys12v1",
            seed=seed + i * 19,
            day_offset=day_off,
            custom_mhw_intensity=mhw_amp,
        )
        # Vary observing system density during U-Net/4DVarNet training, while CondDiff trains on nominal
        sparsity = float(rng.choice([50.0, 100.0, 100.0, 150.0]))
        cf = float(rng.uniform(0.35, 0.72))
        obs = simulate_osse_observations(state, argo_sparsity_pct=sparsity, cloud_fraction=cf, seed=seed + i * 31)

        anom = (state.temp_3d - state.clim_mean_3d).astype(np.float32)
        obs_feats_list.append(build_obs_input_tensor(state, obs))
        target_list.append(torch.from_numpy(anom))
        sst_obs_list.append(torch.from_numpy(obs.sst_anom_obs[None, :, :].astype(np.float32)))
        sst_mask_list.append(torch.from_numpy(obs.sst_mask[None, :, :].astype(np.float32)))
        argo_obs_list.append(torch.from_numpy(obs.argo_grid_anom.astype(np.float32)))
        argo_mask_list.append(torch.from_numpy(obs.argo_mask[None, :, :].astype(np.float32)))
        ssh_obs_list.append(torch.from_numpy((obs.ssh_obs * 10.0)[None, :, :].astype(np.float32)))

        doy_rad = 2.0 * np.pi * state.day_of_year / 365.25
        cond_list.append(
            torch.tensor([np.sin(doy_rad), np.cos(doy_rad), state.enso_index / 2.5, state.iod_index / 2.0], dtype=torch.float32)
        )

        # Residual samples for ObsErrorNet (reanalysis-vs-observation residuals)
        if np.any(obs.sst_mask):
            gy, gx = np.gradient(np.nan_to_num(obs.sst_anom_obs, nan=0.0))
            lg = np.sqrt(gx ** 2 + gy ** 2)
            idx = np.argwhere(obs.sst_mask)[::4]
            for iy, ix in idx:
                sst_err_inputs.append([obs.dist_to_cloud_km[iy, ix] / 100.0, float(lg[iy, ix])])
                resid = abs(float(obs.sst_anom_obs[iy, ix] - anom[0, iy, ix]))
                sst_err_targets.append(max(resid, 0.08))

        for prof in obs.argo_profiles:
            iy, ix = int(prof["iy"]), int(prof["ix"])
            for k in range(0, N_DEPTH, 2):
                argo_err_inputs.append([float(state.eddy_kinetic_proxy[iy, ix]), float(DEPTH_LEVELS[k] / 1000.0)])
                resid = abs(float(prof["anoms"][k] - anom[k, iy, ix]))
                argo_err_targets.append(max(resid, 0.04))

        # 3-day temporal sequences for first 20 samples (for ConvLSTM)
        if i < 20:
            seq_states = generate_ocean_sequence(
                basin_id=basin_id,
                event_id=ev_id,
                model_source="glorys12v1",
                seed=seed + i * 19,
                n_days=3,
                center_day_offset=day_off,
            )
            seq_obs = [
                simulate_osse_observations(s, argo_sparsity_pct=100.0, cloud_fraction=0.60, seed=seed + i * 31 + d)
                for d, s in enumerate(seq_states)
            ]
            seq_feats_list.append(torch.stack([build_obs_input_tensor(s, o) for s, o in zip(seq_states, seq_obs)], dim=0))
            seq_targets.append(torch.from_numpy((seq_states[-1].temp_3d - seq_states[-1].clim_mean_3d).astype(np.float32)))

    return {
        "obs_feats": torch.stack(obs_feats_list, dim=0),
        "targets": torch.stack(target_list, dim=0),
        "sst_obs": torch.stack(sst_obs_list, dim=0),
        "sst_mask": torch.stack(sst_mask_list, dim=0),
        "argo_obs": torch.stack(argo_obs_list, dim=0),
        "argo_mask": torch.stack(argo_mask_list, dim=0),
        "ssh_obs": torch.stack(ssh_obs_list, dim=0),
        "conds": torch.stack(cond_list, dim=0),
        "sst_err_x": torch.tensor(sst_err_inputs, dtype=torch.float32),
        "sst_err_y": torch.tensor(sst_err_targets, dtype=torch.float32),
        "argo_err_x": torch.tensor(argo_err_inputs, dtype=torch.float32),
        "argo_err_y": torch.tensor(argo_err_targets, dtype=torch.float32),
        "seq_feats": torch.stack(seq_feats_list, dim=0),
        "seq_targets": torch.stack(seq_targets, dim=0),
    }


class ModelHub:
    """Singleton container holding trained weights for all classical, neural, and diffusion models."""

    def __init__(self):
        self.dineof = DINEOFReconstructor(n_modes=12)
        self.unet = OceanUNet(base_ch=24, dropout=0.14)
        self.unet_ensemble: List[OceanUNet] = [OceanUNet(base_ch=16, dropout=0.08) for _ in range(5)]
        self.convlstm = OceanConvLSTM(hidden_ch=20)
        self.varnet4d = Ocean4DVarNet(hidden_ch=20, n_iters=3)
        self.vae = OceanLatentVAE(latent_ch=8)
        self.denoiser = EDMLatentDenoiser(latent_ch=8, hidden_ch=32)
        self.obs_error_net = ObsErrorNet()
        self.cond_diffusion = ConditionalDiffusionNet(hidden_ch=24)
        self.conformal_scale: float = 1.12
        self.phyda: Optional[PhyDAOceanAssimilator] = None
        self.is_ready: bool = False

    def load_or_train(self, force_retrain: bool = False) -> None:
        if not force_retrain and CHECKPOINT_PATH.exists():
            try:
                ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
                self.dineof.mean_vec = ckpt["dineof_mean"]
                self.dineof.eof_basis = ckpt["dineof_basis"]
                self.unet.load_state_dict(ckpt["unet"])
                for idx, m in enumerate(self.unet_ensemble):
                    m.load_state_dict(ckpt["unet_ensemble"][idx])
                self.convlstm.load_state_dict(ckpt["convlstm"])
                self.varnet4d.load_state_dict(ckpt["varnet4d"])
                self.vae.load_state_dict(ckpt["vae"])
                self.denoiser.load_state_dict(ckpt["denoiser"])
                self.obs_error_net.load_state_dict(ckpt["obs_error_net"])
                self.cond_diffusion.load_state_dict(ckpt["cond_diffusion"])
                self.conformal_scale = float(ckpt.get("conformal_scale", 1.12))
                self.phyda = PhyDAOceanAssimilator(
                    self.vae,
                    self.denoiser,
                    self.obs_error_net,
                    anchor_unet=self.unet,
                    anchor_varnet=self.varnet4d,
                )
                self.is_ready = True
                return
            except Exception:
                pass

        self._train_all()

    def _train_all(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)

        # 1. Fit DINEOF EOF basis on training basins
        train_anoms, train_sshs, _ = generate_training_dataset(n_samples=64, seed=101)
        self.dineof.fit(train_anoms, train_sshs)

        # 2. Build paired OSSE training tensors from training basins
        data = _build_training_pairs(n_samples=32, seed=2024)
        obs_feats = data["obs_feats"]
        targets = data["targets"]
        ssh_obs = data["ssh_obs"]
        conds = data["conds"]

        # 3. Train primary U-Net regression
        opt = torch.optim.Adam(self.unet.parameters(), lr=6e-3)
        self.unet.train()
        for _ in range(20):
            opt.zero_grad()
            pred = self.unet(obs_feats)
            loss = F.mse_loss(pred, targets)
            loss.backward()
            opt.step()
        self.unet.eval()

        # 4. Train 5-seed Deep Ensemble U-Nets (diverse seeds & subsets)
        for s_idx, model in enumerate(self.unet_ensemble):
            torch.manual_seed(100 + s_idx * 37)
            opt_e = torch.optim.Adam(model.parameters(), lr=7e-3)
            model.train()
            idx_sub = torch.randperm(len(obs_feats))[:24]
            for _ in range(14):
                opt_e.zero_grad()
                loss_e = F.mse_loss(model(obs_feats[idx_sub]), targets[idx_sub])
                loss_e.backward()
                opt_e.step()
            model.eval()

        # 5. Train ConvLSTM / Temporal U-Net
        opt_c = torch.optim.Adam(self.convlstm.parameters(), lr=7e-3)
        self.convlstm.train()
        for _ in range(14):
            opt_c.zero_grad()
            pred_c = self.convlstm(data["seq_feats"])
            loss_c = F.mse_loss(pred_c, data["seq_targets"])
            loss_c.backward()
            opt_c.step()
        self.convlstm.eval()

        # 6. Train 4DVarNet Variational DL
        opt_v = torch.optim.Adam(self.varnet4d.parameters(), lr=6e-3)
        self.varnet4d.train()
        for _ in range(16):
            opt_v.zero_grad()
            pred_v = self.varnet4d(
                obs_feats,
                data["sst_obs"],
                data["sst_mask"],
                data["argo_obs"],
                data["argo_mask"],
                ssh_obs,
            )
            loss_v = F.mse_loss(pred_v, targets)
            loss_v.backward()
            opt_v.step()
        self.varnet4d.eval()

        # 7. Train OceanLatentVAE on joint (T_anom, 10*SSH) ocean states
        x_full = torch.cat([targets, ssh_obs], dim=1)  # (N, 21, 24, 24)
        opt_vae = torch.optim.Adam(self.vae.parameters(), lr=7e-3)
        self.vae.train()
        for _ in range(24):
            opt_vae.zero_grad()
            recon, mu, logvar = self.vae(x_full)
            rec_loss = F.mse_loss(recon, x_full)
            kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            (rec_loss + 0.0025 * kl_loss).backward()
            opt_vae.step()
        self.vae.eval()

        # 8. Train EDMLatentDenoiser on encoded latents (Karras et al., 2022)
        with torch.no_grad():
            z_clean, _ = self.vae.encode(x_full)
        opt_edm = torch.optim.Adam(self.denoiser.parameters(), lr=6e-3)
        self.denoiser.train()
        for _ in range(32):
            opt_edm.zero_grad()
            log_sig = torch.randn((z_clean.shape[0], 1, 1, 1)) * 0.9 - 0.5
            sig = torch.clamp(torch.exp(log_sig), 0.04, 2.5)
            z_noisy = z_clean + sig * torch.randn_like(z_clean)
            z_hat = self.denoiser(z_noisy, sig, conds)
            weight = (sig ** 2 + self.denoiser.sigma_data ** 2) / ((sig * self.denoiser.sigma_data) ** 2 + 1e-4)
            loss_edm = torch.mean(torch.clamp(weight, max=12.0) * ((z_hat - z_clean) ** 2))
            loss_edm.backward()
            opt_edm.step()
        self.denoiser.eval()

        # 9. Train Learned Heteroscedastic ObsErrorNet (Gaussian NLL on residuals)
        opt_err = torch.optim.Adam(self.obs_error_net.parameters(), lr=1e-2)
        self.obs_error_net.train()
        sx, sy = data["sst_err_x"], data["sst_err_y"]
        ax, ay = data["argo_err_x"], data["argo_err_y"]
        for _ in range(40):
            opt_err.zero_grad()
            sig_s = self.obs_error_net.predict_sst_sigma(sx[:, 0] * 100.0, sx[:, 1])
            sig_a = self.obs_error_net.predict_argo_sigma(ax[:, 0], ax[:, 1])
            nll_s = torch.mean(torch.log(sig_s) + 0.5 * ((sy / sig_s) ** 2))
            nll_a = torch.mean(torch.log(sig_a) + 0.5 * ((ay / sig_a) ** 2))
            (nll_s + nll_a).backward()
            opt_err.step()
        self.obs_error_net.eval()

        # 10. Train Conditional Diffusion baseline on nominal subset
        opt_cd = torch.optim.Adam(self.cond_diffusion.parameters(), lr=6e-3)
        self.cond_diffusion.train()
        for _ in range(18):
            opt_cd.zero_grad()
            sig = torch.rand((targets.shape[0],)) * 1.2 + 0.05
            x_noisy = targets + sig.view(-1, 1, 1, 1) * torch.randn_like(targets)
            x_hat = self.cond_diffusion(x_noisy, obs_feats, sig)
            loss_cd = F.mse_loss(x_hat, targets)
            loss_cd.backward()
            opt_cd.step()
        self.cond_diffusion.eval()

        # 11. Split-conformal spread calibration on validation split (2015-2017 equivalent)
        self.phyda = PhyDAOceanAssimilator(
            self.vae,
            self.denoiser,
            self.obs_error_net,
            anchor_unet=self.unet,
            anchor_varnet=self.varnet4d,
        )
        self.conformal_scale = self._calibrate_split_conformal()

        # Persist checkpoint
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dineof_mean": self.dineof.mean_vec,
                "dineof_basis": self.dineof.eof_basis,
                "unet": self.unet.state_dict(),
                "unet_ensemble": [m.state_dict() for m in self.unet_ensemble],
                "convlstm": self.convlstm.state_dict(),
                "varnet4d": self.varnet4d.state_dict(),
                "vae": self.vae.state_dict(),
                "denoiser": self.denoiser.state_dict(),
                "obs_error_net": self.obs_error_net.state_dict(),
                "cond_diffusion": self.cond_diffusion.state_dict(),
                "conformal_scale": self.conformal_scale,
            },
            CHECKPOINT_PATH,
        )
        self.is_ready = True

    def _calibrate_split_conformal(self) -> float:
        """Fit split-conformal spread multiplier on held-out validation states so 90%
        credible intervals achieve ~90% (target 85-95%) empirical coverage (Proposal H3).
        """
        assert self.phyda is not None
        scores = []
        for v_idx in range(3):
            v_state = generate_ocean_state(
                basin_id="andaman_malacca" if v_idx == 0 else "western_pacific",
                event_id="coral_2016_mhw",
                model_source="glorys12v1",
                seed=900 + v_idx * 17,
            )
            v_obs = simulate_osse_observations(v_state, argo_sparsity_pct=100.0, cloud_fraction=0.60, seed=950 + v_idx)
            cfg = PhyDAConfig(n_samples=16, n_steps=8, use_conformal_calibration=True, conformal_scale=1.0, seed=55 + v_idx)
            res = self.phyda.sample_posterior(v_state, v_obs, cfg)
            mask = np.broadcast_to(v_state.ocean_mask[None, :, :], v_state.temp_3d.shape)
            # Nonconformity score: |y - mu| / (q95 - q05)/2
            q05 = np.percentile(res.samples_temp_3d, 5, axis=0)
            q95 = np.percentile(res.samples_temp_3d, 95, axis=0)
            half_width = np.maximum(0.5 * (q95 - q05), 0.08)
            nonconf = np.abs(v_state.temp_3d - res.mean_temp_3d) / half_width
            scores.append(nonconf[mask])

        all_scores = np.concatenate(scores)
        q_hat = float(np.quantile(all_scores, 0.90))
        return float(np.clip(q_hat, 0.85, 2.85))

    def run_method(
        self,
        method_id: str,
        state: OceanState,
        obs: OSSEObservation,
        neighbor_pairs: Optional[List[Tuple[OceanState, OSSEObservation]]] = None,
        phyda_cfg: Optional[PhyDAConfig] = None,
        n_samples: int = 16,
        seed: int = 42,
    ) -> AssimilationResult:
        if not self.is_ready:
            self.load_or_train()
        assert self.phyda is not None

        if method_id == "climatology_persistence":
            prev_s = neighbor_pairs[0][0] if neighbor_pairs else None
            return run_climatology_persistence(state, obs, prev_state=prev_s)
        if method_id == "oi":
            return run_optimal_interpolation(state, obs)
        if method_id == "dineof":
            return self.dineof.reconstruct(state, obs)
        if method_id == "unet":
            return run_unet_inference(self.unet, state, obs)
        if method_id == "convlstm":
            if neighbor_pairs:
                states_s = [p[0] for p in neighbor_pairs] + [state]
                obs_s = [p[1] for p in neighbor_pairs] + [obs]
            else:
                states_s, obs_s = [state, state, state], [obs, obs, obs]
            return run_convlstm_inference(self.convlstm, states_s[-3:], obs_s[-3:])
        if method_id == "varnet4d":
            return run_4dvarnet_inference(self.varnet4d, state, obs)
        if method_id == "mc_dropout":
            return run_mc_dropout_inference(self.unet, state, obs, n_samples=n_samples, seed=seed)
        if method_id == "unet_ensemble":
            return run_deep_ensemble_inference(self.unet_ensemble, state, obs)
        if method_id == "cond_diffusion":
            return run_conditional_diffusion(self.cond_diffusion, state, obs, n_samples=n_samples, seed=seed)
        if method_id == "dps_plain":
            cfg = PhyDAConfig(
                n_samples=n_samples,
                n_steps=6,
                guidance_scale=0.80,
                use_latent_space=False,
                use_static_stability=False,
                use_steric_ssh=False,
                use_vertical_smoothness=False,
                use_learned_obs_error=False,
                use_temporal_window=False,
                use_conformal_calibration=False,
                conformal_scale=1.0,
                seed=seed,
            )
            return self.phyda.sample_posterior(
                state,
                obs,
                cfg,
                neighbor_obs=None,
                method_id="dps_plain",
                method_name="Unconditional Prior + Plain DPS",
            )
        if method_id == "sda":
            cfg = PhyDAConfig(
                n_samples=n_samples,
                n_steps=6,
                guidance_scale=0.90,
                use_latent_space=True,
                use_static_stability=False,
                use_steric_ssh=False,
                use_vertical_smoothness=True,
                use_learned_obs_error=False,
                use_temporal_window=True,
                use_conformal_calibration=True,
                conformal_scale=self.conformal_scale,
                seed=seed,
            )
            return self.phyda.sample_posterior(
                state,
                obs,
                cfg,
                neighbor_obs=neighbor_pairs,
                method_id="sda",
                method_name="SDA Windowed Assimilation",
            )
        if method_id == "phyda_ocean":
            cfg = phyda_cfg or PhyDAConfig(
                n_samples=n_samples,
                n_steps=7,
                guidance_scale=1.0,
                use_latent_space=True,
                use_static_stability=True,
                use_steric_ssh=True,
                use_vertical_smoothness=True,
                use_learned_obs_error=True,
                use_temporal_window=True,
                use_conformal_calibration=True,
                conformal_scale=self.conformal_scale,
                seed=seed,
            )
            if cfg.use_conformal_calibration and cfg.conformal_scale == 1.08:
                cfg.conformal_scale = self.conformal_scale
            return self.phyda.sample_posterior(
                state,
                obs,
                cfg,
                neighbor_obs=neighbor_pairs if cfg.use_temporal_window else None,
                method_id="phyda_ocean",
                method_name="PhyDA-Ocean (Proposed)",
            )

        raise ValueError(f"Unknown method_id: {method_id}")


_HUB: Optional[ModelHub] = None


def get_model_hub() -> ModelHub:
    global _HUB
    if _HUB is None:
        _HUB = ModelHub()
        _HUB.load_or_train()
    return _HUB
