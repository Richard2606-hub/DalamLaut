"""Ocean physical diagnostics and differentiable physics utilities:
- TEOS-10 polynomial density approximation (using temperature + climatological salinity)
- Static stability & density-inversion rate (H5)
- Thermal-wind / thermosteric SSH anomaly relation
- Mixed Layer Depth (MLD) and 20°C isotherm (thermocline) depth
- 3D Hobday et al. (2016, 2018) Marine Heatwave detection & severity categories
- Isotropic 2D wavenumber power spectrum & <100 km spectral ratio (H2)
"""

from typing import Dict, Tuple
import numpy as np

from .config import CLIM_SALINITY, DEPTH_LEVELS, DX_KM, DY_KM


def compute_density_teos10_approx(
    temp_c: np.ndarray,
    salinity_psu: np.ndarray | None = None,
) -> np.ndarray:
    """Approximate seawater potential density sigma_0 (kg/m^3, minus 1000) using a
    Roquet / TEOS-10 48-term inspired polynomial in (T, S) accurate to ~0.02 kg/m^3
    across tropical ocean conditions (4-33 °C, 31-36 PSU).

    Args:
        temp_c: Array with depth along axis 0 -> shape (Z, ...) or (..., Z, Y, X) if depth_axis=-3.
                Here we assume shape (Z, Y, X) or (N, Z, Y, X) with depth at axis -3.
        salinity_psu: Optional salinity array broadcastable to temp_c. Defaults to CLIM_SALINITY.
    """
    t = np.asarray(temp_c, dtype=np.float64)
    if salinity_psu is None:
        if t.ndim == 1:
            s = CLIM_SALINITY.astype(np.float64)
        elif t.ndim == 3:
            s = CLIM_SALINITY[:, None, None].astype(np.float64)
        elif t.ndim == 4:
            s = CLIM_SALINITY[None, :, None, None].astype(np.float64)
        else:
            shape = [1] * t.ndim
            shape[-3] = len(CLIM_SALINITY)
            s = CLIM_SALINITY.reshape(shape).astype(np.float64)
    else:
        s = np.asarray(salinity_psu, dtype=np.float64)

    # UNESCO / TEOS-10 surface reference density polynomial (kg/m^3)
    rho_w = (
        999.842594
        + 6.793952e-2 * t
        - 9.095290e-3 * (t ** 2)
        + 1.001685e-4 * (t ** 3)
        - 1.120083e-6 * (t ** 4)
        + 6.536332e-9 * (t ** 5)
    )
    a = 0.824493 - 4.0899e-3 * t + 7.6438e-5 * (t ** 2) - 8.2467e-7 * (t ** 3) + 5.3875e-9 * (t ** 4)
    b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * (t ** 2)
    c = 4.8314e-4
    rho = rho_w + a * s + b * (s ** 1.5) + c * (s ** 2)
    return (rho - 1000.0).astype(np.float32)


def compute_density_inversion_rate(
    temp_3d: np.ndarray,
    ocean_mask: np.ndarray | None = None,
    tolerance_kg_m3: float = 0.015,
) -> Dict[str, float]:
    """Compute fraction of vertical ocean layer interfaces with static instability
    (density decreasing with depth: rho(z_{k+1}) - rho(z_k) < -tolerance).
    """
    sigma = compute_density_teos10_approx(temp_3d)  # (Z, Y, X) or (N, Z, Y, X)
    if sigma.ndim == 3:
        dsigma = np.diff(sigma, axis=0)  # (Z-1, Y, X)
        inv = dsigma < -tolerance_kg_m3
        if ocean_mask is not None:
            mask3 = np.broadcast_to(ocean_mask[None, :, :], inv.shape)
            total_cells = float(np.sum(mask3))
            inv_cells = float(np.sum(inv & mask3))
            col_inv = float(np.sum(np.any(inv, axis=0) & ocean_mask))
            total_cols = float(np.sum(ocean_mask))
        else:
            total_cells = float(inv.size)
            inv_cells = float(np.sum(inv))
            col_inv = float(np.sum(np.any(inv, axis=0)))
            total_cols = float(inv.shape[1] * inv.shape[2])
    else:
        dsigma = np.diff(sigma, axis=1)  # (N, Z-1, Y, X)
        inv = dsigma < -tolerance_kg_m3
        if ocean_mask is not None:
            mask4 = np.broadcast_to(ocean_mask[None, None, :, :], inv.shape)
            total_cells = float(np.sum(mask4))
            inv_cells = float(np.sum(inv & mask4))
            col_inv = float(np.sum(np.any(inv, axis=1) & ocean_mask[None, :, :]))
            total_cols = float(inv.shape[0] * np.sum(ocean_mask))
        else:
            total_cells = float(inv.size)
            inv_cells = float(np.sum(inv))
            col_inv = float(np.sum(np.any(inv, axis=1)))
            total_cols = float(inv.shape[0] * inv.shape[2] * inv.shape[3])

    cell_rate = (inv_cells / max(total_cells, 1.0)) * 100.0
    col_rate = (col_inv / max(total_cols, 1.0)) * 100.0
    max_inversion = float(np.min(dsigma)) if dsigma.size else 0.0
    return {
        "inversion_cell_pct": round(cell_rate, 3),
        "inversion_column_pct": round(col_rate, 3),
        "worst_dsigma_kg_m3": round(max_inversion, 4),
    }


def compute_steric_ssh_anomaly(
    temp_anom_3d: np.ndarray,
    depths: np.ndarray = DEPTH_LEVELS,
) -> np.ndarray:
    """Compute thermosteric sea surface height anomaly (meters) from 3D temperature anomaly:
    eta_steric(y, x) = integral_0^H alpha(z) * dT(z, y, x) dz
    where thermal expansion coefficient alpha(z) decreases smoothly with depth/temperature
    (~3.1e-4 /K at 29°C surface to ~1.3e-4 /K at 1000 m).
    """
    alpha_z = (1.3e-4 + 1.85e-4 * np.exp(-depths / 220.0)).astype(np.float32)  # (Z,)
    # Trapezoidal layer weights dz
    dz = np.zeros_like(depths, dtype=np.float32)
    dz[0] = 0.5 * (depths[1] - depths[0])
    dz[-1] = 0.5 * (depths[-1] - depths[-2])
    dz[1:-1] = 0.5 * (depths[2:] - depths[:-2])
    weights = alpha_z * dz  # (Z,)

    if temp_anom_3d.ndim == 3:
        return np.tensordot(weights, temp_anom_3d, axes=([0], [0])).astype(np.float32)
    return np.tensordot(temp_anom_3d, weights, axes=([-3], [0])).astype(np.float32)


def compute_mld(
    temp_3d: np.ndarray,
    delta_t: float = 0.2,
    depths: np.ndarray = DEPTH_LEVELS,
) -> np.ndarray:
    """Compute Mixed Layer Depth (m) via the temperature threshold criterion
    |T(z) - T(10m)| >= delta_t (de Boyer Montégut et al., 2004).
    """
    # Reference depth index near 10m (index 2 in DEPTH_LEVELS)
    ref_idx = int(np.argmin(np.abs(depths - 10.0)))
    t_ref = temp_3d[ref_idx]  # (Y, X)
    ny, nx = t_ref.shape
    mld = np.full((ny, nx), depths[-1], dtype=np.float32)

    for k in range(ref_idx + 1, len(depths)):
        diff_prev = t_ref - temp_3d[k - 1]
        diff_curr = t_ref - temp_3d[k]
        crossed = (mld == depths[-1]) & (diff_curr >= delta_t)
        if np.any(crossed):
            denom = np.maximum(diff_curr[crossed] - diff_prev[crossed], 1e-5)
            frac = np.clip((delta_t - diff_prev[crossed]) / denom, 0.0, 1.0)
            mld[crossed] = depths[k - 1] + frac * (depths[k] - depths[k - 1])
    return mld


def compute_isotherm_depth(
    temp_3d: np.ndarray,
    iso_temp: float = 20.0,
    depths: np.ndarray = DEPTH_LEVELS,
) -> np.ndarray:
    """Compute depth (m) of the 20°C isotherm (Z20, classic tropical thermocline proxy)."""
    ny, nx = temp_3d.shape[1], temp_3d.shape[2]
    z20 = np.full((ny, nx), depths[-1], dtype=np.float32)
    # If surface already below iso_temp, set to 0
    z20[temp_3d[0] <= iso_temp] = 0.0

    for k in range(1, len(depths)):
        t_prev = temp_3d[k - 1]
        t_curr = temp_3d[k]
        crossed = (z20 == depths[-1]) & (t_curr <= iso_temp) & (t_prev > iso_temp)
        if np.any(crossed):
            denom = np.maximum(t_prev[crossed] - t_curr[crossed], 1e-5)
            frac = np.clip((t_prev[crossed] - iso_temp) / denom, 0.0, 1.0)
            z20[crossed] = depths[k - 1] + frac * (depths[k] - depths[k - 1])
    return z20


def detect_mhw_3d(
    temp_3d: np.ndarray,
    clim_mean_3d: np.ndarray,
    clim_p90_3d: np.ndarray,
    ocean_mask: np.ndarray | None = None,
    depths: np.ndarray = DEPTH_LEVELS,
) -> Dict[str, object]:
    """Hobday et al. (2016, 2018) Marine Heatwave detection extended to 3D:
    - MHW mask: T(z,y,x) > T_p90(z,y,x)
    - Category (0..4): floor((T - T_clim) / (T_p90 - T_clim)) clipped to [0, 4]
      1: Moderate (1-2x), 2: Strong (2-3x), 3: Severe (3-4x), 4: Extreme (>=4x)
    - Also computes 3D MHW volume (km^3), maximum MHW depth (m), and ocean heat content anomaly (MJ/m^2).
    """
    denom = np.maximum(clim_p90_3d - clim_mean_3d, 0.25)
    anom = temp_3d - clim_mean_3d
    ratio = anom / denom
    mhw_mask = temp_3d > clim_p90_3d

    if ocean_mask is not None:
        mhw_mask = mhw_mask & ocean_mask[None, :, :]

    categories = np.zeros_like(temp_3d, dtype=np.int32)
    categories[mhw_mask] = np.clip(np.floor(ratio[mhw_mask]).astype(np.int32), 1, 4)

    # Layer thickness (m)
    dz = np.zeros_like(depths, dtype=np.float32)
    dz[0] = 0.5 * (depths[1] - depths[0])
    dz[-1] = 0.5 * (depths[-1] - depths[-2])
    dz[1:-1] = 0.5 * (depths[2:] - depths[:-2])

    cell_area_km2 = DX_KM * DY_KM
    cell_vol_km3 = (dz[:, None, None] / 1000.0) * cell_area_km2  # (Z, 1, 1)
    volume_km3 = float(np.sum(mhw_mask * cell_vol_km3))

    # Subsurface MHW mask (below surface, 20 m to 500 m)
    sub_idx = (depths >= 20.0) & (depths <= 500.0)
    subsurface_volume_km3 = float(np.sum(mhw_mask[sub_idx] * cell_vol_km3[sub_idx]))

    # Max depth of MHW at each (y, x)
    depth_grid = depths[:, None, None] * mhw_mask
    max_depth_map = np.max(depth_grid, axis=0).astype(np.float32)
    max_depth_m = float(np.max(max_depth_map)) if np.any(mhw_mask) else 0.0
    mean_mhw_depth_m = float(np.mean(max_depth_map[max_depth_map > 0])) if np.any(max_depth_map > 0) else 0.0

    # Ocean Heat Content Anomaly in upper 300 m: rho0 * cp * integral(dT dz) in MJ/m^2
    rho0_cp = 1025.0 * 3990.0  # J / (m^3 K)
    upper_300 = depths <= 300.0
    ohc_anom_mj_m2 = (
        rho0_cp
        * np.sum(anom[upper_300] * dz[upper_300, None, None], axis=0)
        / 1e6
    ).astype(np.float32)
    if ocean_mask is not None:
        ohc_anom_mj_m2 = np.where(ocean_mask, ohc_anom_mj_m2, 0.0)

    # Surface vs subsurface coverage
    n_ocean = float(np.sum(ocean_mask)) if ocean_mask is not None else float(temp_3d.shape[1] * temp_3d.shape[2])
    surface_mhw_pct = float(np.sum(mhw_mask[0]) / max(n_ocean, 1.0) * 100.0)
    sub_50m_idx = int(np.argmin(np.abs(depths - 50.0)))
    sub_100m_idx = int(np.argmin(np.abs(depths - 100.0)))
    mhw_50m_pct = float(np.sum(mhw_mask[sub_50m_idx]) / max(n_ocean, 1.0) * 100.0)
    mhw_100m_pct = float(np.sum(mhw_mask[sub_100m_idx]) / max(n_ocean, 1.0) * 100.0)

    return {
        "mhw_mask": mhw_mask,
        "categories": categories,
        "max_depth_map": max_depth_map,
        "ohc_anom_mj_m2": ohc_anom_mj_m2,
        "volume_km3": round(volume_km3, 1),
        "subsurface_volume_km3": round(subsurface_volume_km3, 1),
        "max_depth_m": round(max_depth_m, 1),
        "mean_mhw_depth_m": round(mean_mhw_depth_m, 1),
        "surface_mhw_pct": round(surface_mhw_pct, 2),
        "mhw_50m_pct": round(mhw_50m_pct, 2),
        "mhw_100m_pct": round(mhw_100m_pct, 2),
        "mean_ohc_anom_mj_m2": round(float(np.mean(ohc_anom_mj_m2[ocean_mask])) if ocean_mask is not None else float(np.mean(ohc_anom_mj_m2)), 1),
    }


def compute_isotropic_spectrum_2d(
    field_2d: np.ndarray,
    dx_km: float = DX_KM,
    ocean_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute azimuthally averaged 2D wavenumber power spectrum E(k).

    Returns:
        k_bins: wavenumber centers (cycles / km)
        wavelength_km: corresponding wavelengths 1 / k_bins (km)
        psd: isotropic radial power spectral density
    """
    arr = np.asarray(field_2d, dtype=np.float64).copy()
    if ocean_mask is not None:
        mean_val = float(np.mean(arr[ocean_mask])) if np.any(ocean_mask) else 0.0
        arr = np.where(ocean_mask, arr - mean_val, 0.0)
    else:
        arr = arr - np.mean(arr)

    ny, nx = arr.shape
    # 2D Hann window to suppress boundary leakage
    wy = np.hanning(ny)[:, None]
    wx = np.hanning(nx)[None, :]
    window = wy * wx
    arr_win = arr * window
    win_norm = np.sum(window ** 2)

    fft2 = np.fft.fft2(arr_win)
    power2d = (np.abs(fft2) ** 2) / max(win_norm, 1e-8)

    ky = np.fft.fftfreq(ny, d=dx_km)
    kx = np.fft.fftfreq(nx, d=dx_km)
    kxx, kyy = np.meshgrid(kx, ky)
    kr = np.sqrt(kxx ** 2 + kyy ** 2)

    k_max = 0.5 / dx_km  # Nyquist ~ 0.0182 cyc/km (55 km)
    n_bins = min(ny, nx) // 2
    edges = np.linspace(0.0, k_max, n_bins + 1)

    k_centers = []
    psd_vals = []
    for i in range(1, n_bins):
        mask = (kr >= edges[i]) & (kr < edges[i + 1])
        if np.any(mask):
            k_centers.append(0.5 * (edges[i] + edges[i + 1]))
            psd_vals.append(float(np.mean(power2d[mask])))

    k_arr = np.array(k_centers, dtype=np.float64)
    wavelength_km = 1.0 / np.maximum(k_arr, 1e-9)
    psd_arr = np.array(psd_vals, dtype=np.float64)
    return k_arr, wavelength_km, psd_arr


def compute_spectral_ratio_sub100km(
    pred_2d: np.ndarray,
    truth_2d: np.ndarray,
    ocean_mask: np.ndarray | None = None,
    cutoff_km: float = 100.0,
) -> Dict[str, object]:
    """Compute spectral ratio E_pred(k) / E_truth(k) across wavenumbers and mean ratio
    for mesoscale wavelengths < cutoff_km (Proposal H2: regression loses >=30%,
    diffusion keeps spectral ratio within 0.8-1.2).
    """
    k_t, wl_t, psd_t = compute_isotropic_spectrum_2d(truth_2d, ocean_mask=ocean_mask)
    _, _, psd_p = compute_isotropic_spectrum_2d(pred_2d, ocean_mask=ocean_mask)

    ratios = psd_p / np.maximum(psd_t, 1e-10)
    sub100 = wl_t <= cutoff_km
    if np.any(sub100):
        # Geometric/energy-weighted ratio across <100 km band
        sub100_ratio = float(np.sum(psd_p[sub100]) / np.maximum(np.sum(psd_t[sub100]), 1e-10))
    else:
        sub100_ratio = float(np.mean(ratios[-3:]))

    return {
        "wavenumbers_cyc_km": [round(float(x), 5) for x in k_t],
        "wavelengths_km": [round(float(x), 1) for x in wl_t],
        "psd_truth": [round(float(x), 6) for x in psd_t],
        "psd_pred": [round(float(x), 6) for x in psd_p],
        "ratio_curve": [round(float(x), 3) for x in ratios],
        "sub100km_ratio": round(sub100_ratio, 3),
        "variance_loss_pct": round(max(0.0, (1.0 - sub100_ratio) * 100.0), 1),
    }
