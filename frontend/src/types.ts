export interface BasinMeta {
  id: string
  name: string
  short_name: string
  split_role: 'train' | 'test'
  lat_range: [number, number]
  lon_range: [number, number]
  mean_sst: number
  thermocline_depth_m: number
  description: string
  coral_regions: string[]
}

export interface EventMeta {
  id: string
  name: string
  year: number
  day_of_year: number
  basin_default: string
  enso_index: number
  iod_index: number
  mhw_intensity: number
  subsurface_depth_m: number
  split: string
  summary: string
}

export interface MethodMeta {
  id: string
  name: string
  family: string
  probabilistic: string
  description: string
}

export interface MetadataResponse {
  depths_m: number[]
  basins: BasinMeta[]
  events: EventMeta[]
  methods: MethodMeta[]
  pre_registered_splits: {
    train_years: [number, number]
    val_years: [number, number]
    test_years: [number, number]
    primary_metrics: string[]
  }
}

export interface ArgoFloat {
  float_id: string
  iy: number
  ix: number
  lat: number
  lon: number
  temps: number[]
}

export interface SpectralStats {
  wavenumbers_cyc_km: number[]
  wavelengths_km: number[]
  psd_truth: number[]
  psd_pred: number[]
  ratio_curve: number[]
  sub100km_ratio: number
  variance_loss_pct: number
}

export interface MethodMetrics {
  method_id: string
  method_name: string
  family?: string
  probabilistic?: string
  rmse_3d: number
  rmse_surface: number
  rmse_100m: number
  bias_3d: number
  acc_3d: number
  crps_3d: number
  crps_100m: number
  energy_score: number
  coverage_90_pct: number
  spectral_ratio_sub100km: number
  spectral_50m: SpectralStats
  spectral_150m: SpectralStats
  mld_mae_m: number
  z20_mae_m: number
  density_inversion_cell_pct: number
  density_inversion_col_pct: number
  mhw_csi_3d: number
  mhw_csi_subsurface: number
  mhw_pod_subsurface: number
  mhw_far_subsurface: number
  mhw_volume_true_km3: number
  mhw_volume_pred_km3: number
  mhw_volume_rel_err_pct: number
  mhw_max_depth_true_m: number
  mhw_max_depth_pred_m: number
  mhw_max_depth_err_m: number
  ohc_anom_rmse_mj_m2: number
  compute_time_sec: number
  estimated_gpu_sec: number
  error_vs_depth: { depth_m: number; rmse: number; bias: number; spread: number }[]
  error_vs_argo_dist: { bin_label: string; mid_km: number; rmse: number; spread: number; n_cells: number }[]
  spread_skill: { spread: number; skill_rmse: number }[]
  rank_histogram: number[]
}

export interface ReefZoneRisk {
  mean_mhw_prob_pct: number
  high_risk_area_pct: number
  peak_warm_anom_c: number
}

export interface MhwSummaryBlock {
  volume_km3: number
  subsurface_volume_km3: number
  max_depth_m: number
  surface_mhw_pct: number
  mhw_50m_pct: number
  mhw_100m_pct: number
  mean_ohc_anom_mj_m2: number
}

export interface AssimilateResponse {
  grid: {
    depths_m: number[]
    lats: number[]
    lons: number[]
    ocean_mask: number[][]
  }
  context: {
    basin_id: string
    basin_name: string
    event_id: string
    event_name: string
    model_source: string
    year: number
    day_of_year: number
    enso_index: number
    iod_index: number
    cloud_fraction_actual: number
    n_argo_floats: number
  }
  observations: {
    cloud_mask: number[][]
    sst_mask: number[][]
    sst_obs: (number | null)[][]
    ssh_obs_cm: number[][]
    dist_to_argo_km: number[][]
    argo_floats: ArgoFloat[]
  }
  fields: {
    truth_temp_3d: number[][][]
    clim_mean_3d: number[][][]
    clim_p90_3d: number[][][]
    primary_mean_3d: number[][][]
    primary_std_3d: number[][][]
    primary_samples_3d: number[][][][]
    compare_mean_3d: number[][][]
    compare_std_3d: number[][][]
    mhw_prob_3d: number[][][]
    mhw_cat_truth_3d: number[][][]
    mhw_cat_primary_3d: number[][][]
    mhw_max_depth_truth: number[][]
    mhw_max_depth_primary: number[][]
    ohc_anom_primary: number[][]
    mld_truth: number[][]
    mld_primary: number[][]
    z20_truth: number[][]
    z20_primary: number[][]
  }
  mhw_summary: {
    truth: MhwSummaryBlock
    primary: MhwSummaryBlock
    compare: MhwSummaryBlock
    reef_zones: {
      shallow_coral_0_30m: ReefZoneRisk
      mesophotic_reef_30_100m: ReefZoneRisk
      pelagic_fishery_100_300m: ReefZoneRisk
    }
  }
  metrics: {
    primary: MethodMetrics
    compare: MethodMetrics
  }
}

export interface AssimilateParams {
  basin_id: string
  event_id: string
  model_source: string
  method_id: string
  compare_method_id: string
  argo_sparsity_pct: number
  cloud_fraction: number
  n_samples: number
  n_steps: number
  guidance_scale: number
  use_latent_space: boolean
  use_static_stability: boolean
  use_steric_ssh: boolean
  use_vertical_smoothness: boolean
  use_learned_obs_error: boolean
  use_temporal_window: boolean
  use_conformal_calibration: boolean
  seed: number
}

export interface HypothesisResult {
  id: string
  title: string
  statement: string
  status: 'SUPPORTED' | 'PARTIAL'
  evidence: string
  target: string
  observed: string
}

export interface ExperimentsSuite {
  E1: {
    experiment: string
    title: string
    primary_metrics: {
      crps_100m_phyda: number
      subsurface_mhw_csi_phyda: number
    }
    methods: MethodMetrics[]
    by_method: Record<string, MethodMetrics>
    statistics: {
      friedman_crps_100m: { chi2: number; p_value: number; nemenyi_cd: number; mean_ranks: Record<string, number> }
      friedman_mhw_csi: { chi2: number; p_value: number; nemenyi_cd: number; mean_ranks: Record<string, number> }
      pairwise_vs_phyda: {
        baseline_id: string
        baseline_name: string
        crps_100m_diff: number
        crps_100m_ci: [number, number]
        crps_100m_p: number
        crps_100m_p_holm: number
        wilcoxon_crps_p: number
        mhw_csi_diff: number
        mhw_csi_ci: [number, number]
        mhw_csi_p: number
        mhw_csi_p_holm: number
      }[]
    }
  }
  E2: {
    experiment: string
    title: string
    methods_compared: string[]
    sparsity_sweep: {
      argo_sparsity_pct: number
      n_argo_floats: number
      methods: Record<string, { rmse_3d: number; crps_100m: number; mhw_csi_subsurface: number; coverage_90_pct: number }>
    }[]
    cloud_sweep: {
      cloud_fraction_pct: number
      methods: Record<string, { rmse_3d: number; rmse_surface: number; crps_100m: number; mhw_csi_subsurface: number }>
    }[]
  }
  E3: {
    experiment: string
    title: string
    results: {
      method_id: string
      method_name: string
      spectral_ratio_sub100km: number
      spectral_50m: SpectralStats
      spectral_150m: SpectralStats
      mld_mae_m: number
      z20_mae_m: number
      density_inversion_cell_pct: number
    }[]
  }
  E4: {
    experiment: string
    title: string
    events: {
      event_id: string
      event_name: string
      basin_name: string
      year: number
      summary: string
      methods: {
        method_id: string
        method_name: string
        mhw_csi_3d: number
        mhw_csi_subsurface: number
        mhw_pod_subsurface: number
        mhw_far_subsurface: number
        mhw_volume_true_km3: number
        mhw_volume_pred_km3: number
        mhw_volume_rel_err_pct: number
        mhw_max_depth_true_m: number
        mhw_max_depth_pred_m: number
        ohc_anom_rmse_mj_m2: number
      }[]
    }[]
  }
  E5: {
    experiment: string
    title: string
    ablations: {
      ablation_id: string
      label: string
      rmse_3d: number
      crps_100m: number
      coverage_90_pct: number
      spectral_ratio_sub100km: number
      mhw_csi_subsurface: number
      density_inversion_cell_pct: number
      mld_mae_m: number
      estimated_gpu_sec: number
    }[]
  }
  E6: {
    experiment: string
    title: string
    methods_compared: string[]
    region_transfer: {
      basin_id: string
      basin_name: string
      methods: Record<string, { rmse_3d: number; crps_100m: number; mhw_csi_subsurface: number; spectral_ratio_sub100km: number }>
    }[]
    model_transfer: {
      model_source: string
      label: string
      methods: Record<string, { rmse_3d: number; crps_100m: number; mhw_csi_subsurface: number; coverage_90_pct: number }>
    }[]
  }
  E7: {
    experiment: string
    title: string
    basin_id: string
    event_id: string
    used_custom_csv: boolean
    n_assimilated_floats: number
    n_withheld_floats: number
    withheld_float_ids: string[]
    methods: {
      method_id: string
      method_name: string
      withheld_rmse: number
      withheld_crps: number
      withheld_coverage_90_pct: number
      full_grid_rmse: number
      mhw_csi_subsurface: number
    }[]
    profile_comparisons: {
      method_id: string
      method_name: string
      float_id: string
      lat: number
      lon: number
      depths: number[]
      obs_temps: number[]
      pred_mean: number[]
      pred_q05: number[]
      pred_q95: number[]
    }[]
  }
  hypotheses: HypothesisResult[]
  ieee_markdown: string
  ieee_latex: string
}
