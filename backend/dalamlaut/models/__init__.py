"""Assimilator result container and model registry for DalamLaut."""

from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np


@dataclass
class AssimilationResult:
    method_id: str
    method_name: str
    mean_temp_3d: np.ndarray            # (Z, Y, X) reconstructed mean temperature (°C)
    std_temp_3d: np.ndarray             # (Z, Y, X) posterior uncertainty std (°C)
    samples_temp_3d: np.ndarray         # (M, Z, Y, X) ensemble members (°C); M=1 for deterministic
    compute_time_sec: float             # Wall-clock compute time (s)
    estimated_gpu_sec: float            # Estimated compute cost on 1x24GB GPU (Proposal Sec 6.4)
    metadata: Dict[str, object] = field(default_factory=dict)
