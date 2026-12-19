"""Physically grounded 3D Ocean State Generator for Southeast Asian Seas (GLORYS12V1-like
and HYCOM/ORAS5-like transfer models) plus real Argo/grid CSV/JSON/NPZ data utilities.

Produces realistic:
- 3D temperature T(z, y, x) over 0-1000 m (20 stretched levels, 1/4° horizontal grid)
- Coupled thermosteric + barotropic SSH anomaly
- Multi-scale mesoscale eddies resolving < 100 km wavelengths (k^-2.3 spectrum)
- Realistic tropical stratification (mixed layer, sharp thermocline / 20°C isotherm, deep ocean)
- Surface and subsurface-intensified Marine Heatwaves (Hobday 1993-2022 climatology + p90)
- Temporally evolving 4D sequences (westward Rossby-like propagation + eddy rotation)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import (
    BASINS,
    DEPTH_LEVELS,
    DX_KM,
    DY_KM,
    EVENTS,
    GRID_NX,
    GRID_NY,
    N_DEPTH,
)
from .physics import compute_steric_ssh_anomaly


@dataclass
class OceanState:
    basin_id: str
    model_source: str  # "glorys12v1" or "hycom_oras5"
    year: int
    day_of_year: int
    enso_index: float
    iod_index: float
    depths: np.ndarray            # (Z,)
    lats: np.ndarray              # (Y,)
    lons: np.ndarray              # (X,)
    ocean_mask: np.ndarray        # (Y, X) bool
    temp_3d: np.ndarray           # (Z, Y, X) °C
    clim_mean_3d: np.ndarray      # (Z, Y, X) °C
    clim_p90_3d: np.ndarray       # (Z, Y, X) °C
    ssh_anom: np.ndarray          # (Y, X) m
    eddy_kinetic_proxy: np.ndarray  # (Y, X) normalized [0, 1]


def build_basin_ocean_mask(basin_id: str) -> np.ndarray:
    """Create a realistic land/ocean mask for each Southeast Asian basin."""
    y = np.linspace(0.0, 1.0, GRID_NY)[:, None]
    x = np.linspace(0.0, 1.0, GRID_NX)[None, :]
    mask = np.ones((GRID_NY, GRID_NX), dtype=bool)

    if basin_id == "south_china_sea":
        # Vietnam coast on far west edge & Palawan/Luzon corner on east edge
        mask[(x < 0.08) & (y > 0.25) & (y < 0.85)] = False
        mask[(x > 0.90) & (y < 0.35)] = False
        mask[(x > 0.92) & (y > 0.72)] = False
    elif basin_id == "sulu_sulawesi":
        # Borneo corner (SW) & Mindanao/Sulu archipelago sill
        mask[(x < 0.16) & (y < 0.42)] = False
        mask[(x > 0.84) & (y > 0.58)] = False
        # Small Sulu island chain
        mask[(np.abs(y - 0.46) < 0.04) & (x > 0.35) & (x < 0.45)] = False
        mask[(np.abs(y - 0.50) < 0.04) & (x > 0.58) & (x < 0.66)] = False
    elif basin_id == "andaman_malacca":
        # Malay Peninsula / Sumatra margins on east/south-east
        mask[(x > 0.82) & (y < 0.78)] = False
        mask[(x < 0.12) & (y > 0.55) & (y < 0.82)] = False
    elif basin_id == "western_pacific":
        # Open ocean training box with tiny Luzon margin on far west
        mask[(x < 0.06) & (y < 0.45)] = False
    elif basin_id == "indian_ocean":
        # Sumatra coast on NE corner
        mask[(x > 0.84) & (y > 0.65)] = False

    return mask


def compute_basin_climatology(
    basin_id: str,
    day_of_year: int,
    model_source: str = "glorys12v1",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute realistic 1993-2022 seasonal climatological mean T_clim(z,y,x)
    and 90th percentile threshold T_p90(z,y,x) for Hobday MHW detection.
    """
    cfg = BASINS[basin_id]
    z = DEPTH_LEVELS[:, None, None]  # (Z, 1, 1)
    y = np.linspace(-1.0, 1.0, GRID_NY)[None, :, None]
    x = np.linspace(-1.0, 1.0, GRID_NX)[None, None, :]

    # Seasonal monsoon cycle (peaks May-Aug in northern SEA)
    phase = 2.0 * np.pi * (day_of_year - 165.0) / 365.25
    seasonal_sst = 0.85 * np.cos(phase) + 0.25 * np.sin(2.0 * phase)

    # Latitudinal / basin gradient (cooler slightly poleward, slight east-west warm pool tilt)
    t_surf = cfg.mean_sst + seasonal_sst - 0.45 * y + 0.25 * x
    t_deep = 4.6  # ~4.6 °C at 1000 m in tropical SEA

    # Thermocline depth & sharpness (differs slightly between GLORYS and HYCOM/ORAS5!)
    z_thermo = cfg.thermocline_depth_m + 10.0 * x - 8.0 * y
    thermo_width = 58.0
    mld_base = 34.0 + 6.0 * np.sin(phase)

    if model_source == "hycom_oras5":
        # Distinct vertical stratification physics for RQ5 model-held-out test
        z_thermo = z_thermo + 14.0
        thermo_width = 48.0
        t_surf = t_surf - 0.18
        mld_base = mld_base + 5.0

    # Smooth realistic tropical temperature profile: near-isothermal mixed layer -> sharp thermocline -> exponential deep tail
    s_curve = 0.5 * (1.0 - np.tanh((z - z_thermo) / thermo_width))
    # Flatten upper mixed layer gently
    ml_boost = 0.08 * (t_surf - t_deep) * np.exp(-((z / np.maximum(mld_base, 12.0)) ** 2))
    deep_tail = 3.2 * np.exp(-z / 420.0)
    t_clim = t_deep + (t_surf - t_deep - 3.2) * s_curve + deep_tail + ml_boost * 0.25

    # Guarantee monotonic climatological stratification
    t_clim = np.minimum.accumulate(t_clim, axis=0).astype(np.float32)

    # 90th percentile offset (Hobday threshold): ~0.95°C at surface, peaking ~1.25°C in thermocline, decaying at depth
    p90_offset = (
        0.88 * np.exp(-z / 260.0)
        + 0.42 * np.exp(-(((z - z_thermo) / 55.0) ** 2))
        + 0.12
    ).astype(np.float32)
    t_p90 = (t_clim + p90_offset).astype(np.float32)
    return t_clim, t_p90


def _generate_multiscale_eddy_field(
    rng: np.random.Generator,
    ny: int,
    nx: int,
    spectral_slope: float = 2.25,
    time_shift_x: float = 0.0,
    time_shift_y: float = 0.0,
) -> np.ndarray:
    """Generate a realistic 2D isotropic mesoscale eddy field with power-law spectrum
    E(k) ~ k^(-spectral_slope) so < 100 km mesoscale structure has realistic variance.
    Supports continuous sub-grid Rossby-wave advection via Fourier phase shift.
    """
    ky = np.fft.fftfreq(ny, d=DY_KM)
    kx = np.fft.fftfreq(nx, d=DX_KM)
    kxx, kyy = np.meshgrid(kx, ky)
    kr = np.sqrt(kxx ** 2 + kyy ** 2)

    # White noise in spectral domain
    white = rng.standard_normal((ny, nx))
    spec = np.fft.fft2(white)

    # Power-law envelope peaking at mesoscale (~180 km) with realistic k^-2.25 tail to Nyquist (55 km)
    k0 = 1.0 / 180.0
    amp = 1.0 / np.power(kr ** 2 + k0 ** 2, spectral_slope / 4.0)
    amp[0, 0] = 0.0

    # Fourier phase shift for smooth temporal advection (westward Rossby propagation)
    phase_shift = np.exp(-2j * np.pi * (kxx * time_shift_x + kyy * time_shift_y))
    field = np.real(np.fft.ifft2(spec * amp * phase_shift))
    std = float(np.std(field))
    if std > 1e-8:
        field = field / std
    return field.astype(np.float32)


def _enforce_static_stability_np(temp_3d: np.ndarray, min_drop_per_level: float = 0.01) -> np.ndarray:
    """Ensure truth ocean states are physically statically stable (no unrealistic density inversions)."""
    out = temp_3d.copy()
    for k in range(1, out.shape[0]):
        # Allow near-isothermal mixed layer in top 30m, strictly non-increasing below
        tol = 0.005 if DEPTH_LEVELS[k] <= 30.0 else min_drop_per_level
        out[k] = np.minimum(out[k], out[k - 1] - tol * (DEPTH_LEVELS[k] - DEPTH_LEVELS[k - 1]) / 25.0)
    return out


def generate_ocean_state(
    basin_id: str = "south_china_sea",
    event_id: Optional[str] = "scs_2020_mhw",
    model_source: str = "glorys12v1",
    seed: int = 42,
    day_offset: int = 0,
    custom_mhw_intensity: Optional[float] = None,
) -> OceanState:
    """Generate a single 3D truth ocean state for a given basin, event scenario,
    truth physics model (GLORYS12V1 or HYCOM/ORAS5), seed, and day offset.
    """
    cfg = BASINS[basin_id]
    ev = EVENTS[event_id] if (event_id and event_id in EVENTS) else EVENTS["scs_2020_mhw"]

    day_of_year = int((ev.day_of_year + day_offset - 1) % 365 + 1)
    ocean_mask = build_basin_ocean_mask(basin_id)
    clim_mean, clim_p90 = compute_basin_climatology(basin_id, day_of_year, model_source=model_source)

    # Deterministic base seed for spatial eddies + day_offset drives smooth propagation
    rng = np.random.default_rng(seed)

    # Westward Rossby phase speed ~ 12 km/day (~0.45 grid cells/day)
    shift_x = -12.0 * day_offset
    shift_y = 2.5 * day_offset

    # Baroclinic Mode 1 (surface-to-thermocline coherent eddies) & Mode 2 (subsurface-intensified lenses)
    slope = 2.15 if model_source == "glorys12v1" else 1.95
    mode1_xy = _generate_multiscale_eddy_field(rng, GRID_NY, GRID_NX, spectral_slope=slope, time_shift_x=shift_x, time_shift_y=shift_y)
    mode2_xy = _generate_multiscale_eddy_field(rng, GRID_NY, GRID_NX, spectral_slope=slope - 0.15, time_shift_x=shift_x * 0.65, time_shift_y=-shift_y * 0.5)
    fine_xy = _generate_multiscale_eddy_field(rng, GRID_NY, GRID_NX, spectral_slope=1.55, time_shift_x=shift_x * 1.15, time_shift_y=shift_y)

    z = DEPTH_LEVELS[:, None, None]
    z_thermo = cfg.thermocline_depth_m + (14.0 if model_source == "hycom_oras5" else 0.0)

    # Vertical structure functions
    # Mode 1 peaks near thermocline and extends to surface
    v_mode1 = 0.55 * np.exp(-z / 180.0) + 0.95 * np.exp(-(((z - z_thermo) / 68.0) ** 2))
    # Mode 2 has subsurface maximum & opposite weak tail at depth (creates hidden subsurface eddies!)
    v_mode2 = (
        1.10 * np.exp(-(((z - (z_thermo * 0.72)) / 42.0) ** 2))
        - 0.28 * np.exp(-(((z - (z_thermo * 1.85)) / 95.0) ** 2))
    )
    # Fine mesoscale filaments (<100 km) concentrated in upper 250 m
    v_fine = 0.52 * np.exp(-z / 145.0) + 0.40 * np.exp(-(((z - 75.0) / 45.0) ** 2))

    # Scale anomalies by basin eddy energy
    e_scale = cfg.eddy_energy_scale * (1.12 if model_source == "hycom_oras5" else 1.0)
    anom = (
        e_scale * 0.72 * v_mode1 * mode1_xy[None, :, :]
        + e_scale * 0.58 * v_mode2 * mode2_xy[None, :, :]
        + e_scale * 0.34 * v_fine * fine_xy[None, :, :]
    )

    # Large-scale ENSO / IOD background warm/cool forcing
    large_scale = (0.38 * ev.enso_index + 0.28 * ev.iod_index) * np.exp(-z / 240.0)
    anom = anom + large_scale

    # Structured 3D Marine Heatwave core (compound surface + deeper subsurface warm blob!)
    mhw_amp = ev.mhw_intensity if custom_mhw_intensity is None else custom_mhw_intensity
    # Temporal evolution envelope over a +/- 10-day window
    time_env = float(np.exp(-((day_offset / 12.0) ** 2)))

    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, GRID_NY), np.linspace(0.0, 1.0, GRID_NX), indexing="ij")
    # Primary MHW anticyclonic warm core + secondary filament
    cx1 = 0.48 + 0.08 * np.sin(seed * 0.7) - 0.012 * day_offset
    cy1 = 0.52 + 0.08 * np.cos(seed * 1.1)
    cx2 = 0.66 - 0.06 * np.cos(seed * 0.5) - 0.010 * day_offset
    cy2 = 0.36 + 0.07 * np.sin(seed * 0.9)

    r1_sq = ((xx - cx1) / 0.24) ** 2 + ((yy - cy1) / 0.20) ** 2
    r2_sq = ((xx - cx2) / 0.17) ** 2 + ((yy - cy2) / 0.18) ** 2
    blob_xy = np.exp(-0.5 * r1_sq) + 0.68 * np.exp(-0.5 * r2_sq)
    # Modulate blob edges by fine mesoscale filaments so heatwave boundaries are realistically crinkled
    blob_xy = np.clip(blob_xy * (1.0 + 0.24 * fine_xy), 0.0, 1.5)

    # Vertical shape of MHW: warm at surface AND intensified at subsurface_depth_m (50-150 m)
    v_mhw = (
        0.58 * np.exp(-z / 95.0)
        + 0.92 * np.exp(-(((z - ev.subsurface_depth_m) / max(ev.subsurface_thickness_m, 25.0)) ** 2))
    )
    anom = anom + (mhw_amp * time_env) * v_mhw * blob_xy[None, :, :]

    # Add small realistic deep-ocean variability
    deep_rng = np.random.default_rng(seed + 1009 + day_offset)
    deep_noise = gaussian_filter(deep_rng.standard_normal((N_DEPTH, GRID_NY, GRID_NX)), sigma=(1.2, 1.8, 1.8))
    anom = anom + 0.12 * deep_noise * np.exp(-z / 550.0)

    temp_3d = clim_mean + anom
    temp_3d = _enforce_static_stability_np(temp_3d).astype(np.float32)

    # Mask land to climatology / NaN-safe fill (kept finite for tensor ops, ocean_mask used in all metrics)
    temp_3d = np.where(ocean_mask[None, :, :], temp_3d, clim_mean)

    # Coupled SSH anomaly: thermosteric heat content + subtle barotropic component
    final_anom = temp_3d - clim_mean
    ssh_steric = compute_steric_ssh_anomaly(final_anom)
    barotropic = 0.022 * gaussian_filter(mode1_xy, sigma=1.6)
    ssh_anom = np.where(ocean_mask, ssh_steric + barotropic, 0.0).astype(np.float32)

    # Eddy kinetic energy proxy (horizontal gradient magnitude at 50 m) for learned obs error model
    idx50 = int(np.argmin(np.abs(DEPTH_LEVELS - 50.0)))
    gy, gx = np.gradient(final_anom[idx50])
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    eke = grad_mag / max(float(np.percentile(grad_mag[ocean_mask], 95)), 1e-5)
    eke = np.clip(eke, 0.0, 1.5).astype(np.float32)

    lats = np.linspace(cfg.lat_range[0], cfg.lat_range[1], GRID_NY, dtype=np.float32)
    lons = np.linspace(cfg.lon_range[0], cfg.lon_range[1], GRID_NX, dtype=np.float32)

    return OceanState(
        basin_id=basin_id,
        model_source=model_source,
        year=ev.year,
        day_of_year=day_of_year,
        enso_index=ev.enso_index,
        iod_index=ev.iod_index,
        depths=DEPTH_LEVELS.copy(),
        lats=lats,
        lons=lons,
        ocean_mask=ocean_mask,
        temp_3d=temp_3d,
        clim_mean_3d=clim_mean,
        clim_p90_3d=clim_p90,
        ssh_anom=ssh_anom,
        eddy_kinetic_proxy=eke,
    )


def generate_ocean_sequence(
    basin_id: str = "south_china_sea",
    event_id: Optional[str] = "scs_2020_mhw",
    model_source: str = "glorys12v1",
    seed: int = 42,
    n_days: int = 5,
    center_day_offset: int = 0,
) -> List[OceanState]:
    """Generate a temporally coherent sequence of daily 3D ocean states for
    ConvLSTM / Temporal U-Net and SDA / PhyDA-Ocean multi-day window assimilation.
    """
    half = n_days // 2
    return [
        generate_ocean_state(
            basin_id=basin_id,
            event_id=event_id,
            model_source=model_source,
            seed=seed,
            day_offset=center_day_offset + (d - half),
        )
        for d in range(n_days)
    ]


def generate_training_dataset(
    basins: Tuple[str, ...] = ("western_pacific", "indian_ocean"),
    n_samples: int = 64,
    seed: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a compact training set of (temp_anom_3d, ssh_anom, cond_vec) from
    the training basins (1993-2014 equivalent climatological/eddy distribution).
    """
    rng = np.random.default_rng(seed)
    anoms = []
    sshs = []
    conds = []
    event_keys = list(EVENTS.keys())

    for i in range(n_samples):
        basin_id = basins[i % len(basins)]
        ev_id = event_keys[i % len(event_keys)]
        custom_mhw = float(rng.uniform(0.1, 2.7))
        day_off = int(rng.integers(-60, 60))
        state = generate_ocean_state(
            basin_id=basin_id,
            event_id=ev_id,
            model_source="glorys12v1",
            seed=seed + i * 17,
            day_offset=day_off,
            custom_mhw_intensity=custom_mhw,
        )
        anoms.append((state.temp_3d - state.clim_mean_3d).astype(np.float32))
        sshs.append(state.ssh_anom.astype(np.float32))
        doy_rad = 2.0 * np.pi * state.day_of_year / 365.25
        conds.append(
            np.array(
                [np.sin(doy_rad), np.cos(doy_rad), state.enso_index / 2.5, state.iod_index / 2.0],
                dtype=np.float32,
            )
        )

    return np.stack(anoms, axis=0), np.stack(sshs, axis=0), np.stack(conds, axis=0)


def parse_custom_argo_csv(
    csv_text: str,
    state: OceanState,
) -> List[Dict[str, object]]:
    """Parse user-uploaded real Argo profiles CSV into structured float profiles mapped
    onto the basin grid for E7 real-data assimilation & validation.

    Expected CSV columns (case-insensitive): float_id, lat, lon, depth_m, temp_c
    """
    lines = [ln.strip() for ln in csv_text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("CSV must contain a header row and at least one observation row.")

    headers = [h.strip().lower() for h in lines[0].split(",")]
    required = {"float_id", "lat", "lon", "depth_m", "temp_c"}
    if not required.issubset(set(headers)):
        raise ValueError(f"CSV must contain columns: {sorted(required)}. Found: {headers}")

    idx_id = headers.index("float_id")
    idx_lat = headers.index("lat")
    idx_lon = headers.index("lon")
    idx_z = headers.index("depth_m")
    idx_t = headers.index("temp_c")

    grouped: Dict[str, List[Tuple[float, float, float, float]]] = {}
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < len(headers):
            continue
        fid = parts[idx_id]
        lat = float(parts[idx_lat])
        lon = float(parts[idx_lon])
        z = float(parts[idx_z])
        t = float(parts[idx_t])
        grouped.setdefault(fid, []).append((lat, lon, z, t))

    profiles = []
    for fid, pts in grouped.items():
        lat = float(np.mean([p[0] for p in pts]))
        lon = float(np.mean([p[1] for p in pts]))
        iy = int(np.argmin(np.abs(state.lats - lat)))
        ix = int(np.argmin(np.abs(state.lons - lon)))
        zs = np.array([p[2] for p in pts], dtype=np.float32)
        ts = np.array([p[3] for p in pts], dtype=np.float32)
        order = np.argsort(zs)
        zs, ts = zs[order], ts[order]
        # Interpolate onto standard DEPTH_LEVELS
        interp_t = np.interp(state.depths, zs, ts).astype(np.float32)
        profiles.append(
            {
                "float_id": fid,
                "lat": round(lat, 3),
                "lon": round(lon, 3),
                "iy": iy,
                "ix": ix,
                "temps": interp_t,
            }
        )
    return profiles
