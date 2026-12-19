"""Domain configuration, vertical grid, Southeast Asian basins, historical MHW events,
and pre-registered experimental splits for DalamLaut / PhyDA-Ocean.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# 20 stretched vertical levels from 0 m to 1000 m (GLORYS-like vertical spacing)
DEPTH_LEVELS = np.array(
    [0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 125.0, 150.0,
     200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0],
    dtype=np.float32,
)
N_DEPTH = len(DEPTH_LEVELS)

# Horizontal grid (1/4 deg in tropical SEA ~ 27.5 km spacing -> Nyquist = 55 km, resolves < 100 km mesoscale)
GRID_NY = 24
GRID_NX = 24
DX_KM = 27.5
DY_KM = 27.5

# Pre-registered splits (Proposal Section 5)
PRE_REGISTERED_SPLITS = {
    "train_years": (1993, 2014),
    "val_years": (2015, 2017),
    "test_years": (2018, 2024),
    "primary_metrics": [
        "crps_100m",
        "subsurface_mhw_csi_scs",
    ],
}

# Climatological vertical salinity profile (PSU) representative of tropical SEA seas
CLIM_SALINITY = np.array(
    [33.15, 33.20, 33.28, 33.42, 33.62, 33.95, 34.25, 34.48, 34.60, 34.65,
     34.62, 34.56, 34.50, 34.45, 34.43, 34.44, 34.47, 34.50, 34.53, 34.56],
    dtype=np.float32,
)


@dataclass(frozen=True)
class BasinConfig:
    id: str
    name: str
    short_name: str
    split_role: str  # "test" or "train"
    lat_range: Tuple[float, float]
    lon_range: Tuple[float, float]
    mean_sst: float
    thermocline_depth_m: float
    eddy_energy_scale: float
    description: str
    coral_regions: Tuple[str, ...]


BASINS: Dict[str, BasinConfig] = {
    "south_china_sea": BasinConfig(
        id="south_china_sea",
        name="South China Sea",
        short_name="SCS",
        split_role="test",
        lat_range=(8.0, 14.5),
        lon_range=(110.0, 116.5),
        mean_sst=29.2,
        thermocline_depth_m=118.0,
        eddy_energy_scale=1.15,
        description="Central South China Sea including Spratly/Paracel reef banks and strong mesoscale eddy dipole corridor.",
        coral_regions=("Spratly Reefs", "Scarborough Shoal", "Paracel Shelf"),
    ),
    "sulu_sulawesi": BasinConfig(
        id="sulu_sulawesi",
        name="Sulu–Sulawesi Seas",
        short_name="Sulu–Sulawesi",
        split_role="test",
        lat_range=(2.5, 9.0),
        lon_range=(118.5, 125.0),
        mean_sst=29.5,
        thermocline_depth_m=132.0,
        eddy_energy_scale=1.05,
        description="Heart of the Coral Triangle with deep silled basins, warm pool thermocline, and high reef biodiversity.",
        coral_regions=("Tubbataha Reef", "Semporna Reefs", "Bunaken Marine Park"),
    ),
    "andaman_malacca": BasinConfig(
        id="andaman_malacca",
        name="Andaman Sea & Malacca Approaches",
        short_name="Andaman–Malacca",
        split_role="test",
        lat_range=(5.5, 12.0),
        lon_range=(93.0, 99.5),
        mean_sst=29.0,
        thermocline_depth_m=105.0,
        eddy_energy_scale=0.95,
        description="Eastern Indian Ocean marginal sea sensitive to Indian Ocean Dipole (IOD) and shelf-break internal waves.",
        coral_regions=("Surin & Similan Islands", "Andaman Archipelago", "Langkawi Shelf"),
    ),
    "western_pacific": BasinConfig(
        id="western_pacific",
        name="Western Pacific Box (Training)",
        short_name="WestPac",
        split_role="train",
        lat_range=(12.0, 18.5),
        lon_range=(126.0, 132.5),
        mean_sst=28.9,
        thermocline_depth_m=148.0,
        eddy_energy_scale=1.25,
        description="Open Western Pacific warm-pool training box with energetic mesoscale eddies (used for RQ5 region-held-out transfer).",
        coral_regions=("Philippine Sea Ridge",),
    ),
    "indian_ocean": BasinConfig(
        id="indian_ocean",
        name="Eastern Indian Ocean Box (Training)",
        short_name="EastIO",
        split_role="train",
        lat_range=(-7.0, -0.5),
        lon_range=(93.0, 99.5),
        mean_sst=28.4,
        thermocline_depth_m=112.0,
        eddy_energy_scale=1.0,
        description="Tropical Eastern Indian Ocean training box driven by IOD and Wyrtki jet thermocline variability.",
        coral_regions=("Mentawai Islands",),
    ),
}


@dataclass(frozen=True)
class EventScenario:
    id: str
    name: str
    year: int
    day_of_year: int
    basin_default: str
    enso_index: float  # Nino 3.4 anomaly (°C)
    iod_index: float   # DMI anomaly (°C)
    mhw_intensity: float  # Peak anomaly scale (°C)
    subsurface_depth_m: float  # Core depth of subsurface warm lens
    subsurface_thickness_m: float
    split: str
    summary: str


EVENTS: Dict[str, EventScenario] = {
    "scs_2020_mhw": EventScenario(
        id="scs_2020_mhw",
        name="2020 South China Sea Subsurface MHW",
        year=2020,
        day_of_year=225,
        basin_default="south_china_sea",
        enso_index=0.65,
        iod_index=0.40,
        mhw_intensity=2.45,
        subsurface_depth_m=65.0,
        subsurface_thickness_m=75.0,
        split="test",
        summary="Severe August 2020 marine heatwave with a deep warm anticyclonic core reaching >140 m, driving widespread coral bleaching.",
    ),
    "scs_2023_2024_mhw": EventScenario(
        id="scs_2023_2024_mhw",
        name="2023–2024 El Niño Compound MHW",
        year=2024,
        day_of_year=145,
        basin_default="south_china_sea",
        enso_index=1.85,
        iod_index=0.85,
        mhw_intensity=2.85,
        subsurface_depth_m=80.0,
        subsurface_thickness_m=90.0,
        split="test",
        summary="Record-breaking 2023–2024 El Niño warm event combining extreme surface warming with deep thermocline depression.",
    ),
    "sulu_2019_mhw": EventScenario(
        id="sulu_2019_mhw",
        name="2019–2020 Sulu–Sulawesi Deep MHW",
        year=2019,
        day_of_year=305,
        basin_default="sulu_sulawesi",
        enso_index=0.55,
        iod_index=1.40,
        mhw_intensity=2.20,
        subsurface_depth_m=95.0,
        subsurface_thickness_m=80.0,
        split="test",
        summary="Subsurface-intensified heatwave partially hidden beneath weak surface anomalies during the strong 2019 positive IOD.",
    ),
    "coral_2016_mhw": EventScenario(
        id="coral_2016_mhw",
        name="2016 Super El Niño Coral Bleaching MHW",
        year=2016,
        day_of_year=160,
        basin_default="andaman_malacca",
        enso_index=2.10,
        iod_index=-0.30,
        mhw_intensity=2.60,
        subsurface_depth_m=55.0,
        subsurface_thickness_m=65.0,
        split="val",
        summary="Validation-split extreme heatwave impacting Andaman and South China Sea shallow and mesophotic reefs.",
    ),
    "normal_2021": EventScenario(
        id="normal_2021",
        name="2021 Neutral Monsoon Reference State",
        year=2021,
        day_of_year=210,
        basin_default="south_china_sea",
        enso_index=-0.35,
        iod_index=-0.10,
        mhw_intensity=0.35,
        subsurface_depth_m=40.0,
        subsurface_thickness_m=35.0,
        split="test",
        summary="Background mesoscale eddy state without basin-scale MHW (control for false alarm rate evaluation).",
    ),
}

METHOD_CATALOG: List[Dict[str, str]] = [
    {
        "id": "climatology_persistence",
        "name": "Climatology + Persistence",
        "family": "Classical",
        "probabilistic": "no",
        "description": "Seasonal climatology plus damped surface anomaly persistence.",
    },
    {
        "id": "oi",
        "name": "Optimal Interpolation (OI)",
        "family": "Classical",
        "probabilistic": "gaussian",
        "description": "Gaussian-covariance 3D optimal interpolation with tuned horizontal & vertical length scales.",
    },
    {
        "id": "dineof",
        "name": "DINEOF (EOF Gap-Filling)",
        "family": "Classical",
        "probabilistic": "no",
        "description": "Iterative truncated empirical orthogonal function (EOF) reconstruction (Beckers & Rixen, 2003).",
    },
    {
        "id": "unet",
        "name": "3D U-Net Regression",
        "family": "Regression DL",
        "probabilistic": "no",
        "description": "Multi-scale encoder-decoder regression mapping masked SST, SSH, and gridded Argo to 3D temperature.",
    },
    {
        "id": "convlstm",
        "name": "ConvLSTM / Temporal U-Net",
        "family": "Regression DL",
        "probabilistic": "no",
        "description": "Temporal sequence assimilator integrating multi-day observation history.",
    },
    {
        "id": "varnet4d",
        "name": "4DVarNet Variational DL",
        "family": "Regression DL",
        "probabilistic": "no",
        "description": "Learned variational assimilation minimizing observation & dynamical prior cost (Fablet et al., 2021).",
    },
    {
        "id": "mc_dropout",
        "name": "U-Net + MC Dropout",
        "family": "Regression Uncertainty",
        "probabilistic": "yes",
        "description": "Stochastic forward passes through U-Net with spatial dropout for epistemic spread.",
    },
    {
        "id": "unet_ensemble",
        "name": "U-Net Deep Ensemble (5 seeds)",
        "family": "Regression Uncertainty",
        "probabilistic": "yes",
        "description": "Five independently initialized U-Net models estimating ensemble mean and spread.",
    },
    {
        "id": "cond_diffusion",
        "name": "Conditional Diffusion",
        "family": "Diffusion",
        "probabilistic": "yes",
        "description": "Amortised conditional denoiser trained directly on (obs → state) pairs for fixed observing systems.",
    },
    {
        "id": "dps_plain",
        "name": "Unconditional Prior + Plain DPS",
        "family": "Diffusion",
        "probabilistic": "yes",
        "description": "Pixel/latent diffusion posterior sampling (Chung et al., 2023) without physics guidance or learned obs error.",
    },
    {
        "id": "sda",
        "name": "SDA Windowed Assimilation",
        "family": "Diffusion",
        "probabilistic": "yes",
        "description": "Score-based data assimilation over overlapping 3–5 day temporal windows (Rozet & Louppe, 2023).",
    },
    {
        "id": "phyda_ocean",
        "name": "PhyDA-Ocean (Proposed)",
        "family": "Proposed",
        "probabilistic": "yes",
        "description": "Latent EDM diffusion prior + annealed DPS + learned heteroscedastic obs error + TEOS-10 physics guidance + SDA windowing + conformal calibration.",
    },
]
