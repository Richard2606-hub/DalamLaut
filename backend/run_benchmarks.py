"""CLI entrypoint to train/load DalamLaut models and execute the full E1-E7 benchmark suite."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dalamlaut.experiments import get_or_run_full_suite
from dalamlaut.training import get_model_hub


def main():
    parser = argparse.ArgumentParser(description="Train DalamLaut models and run E1-E7 benchmarks.")
    parser.add_argument("--retrain", action="store_true", help="Force retrain PyTorch checkpoints from scratch")
    parser.add_argument("--rerun", action="store_true", help="Force recompute E1-E7 benchmark suite")
    args = parser.parse_args()

    t0 = time.time()
    from dalamlaut.training import ModelHub
    if args.retrain:
        hub = ModelHub()
        hub.load_or_train(force_retrain=True)
    else:
        hub = get_model_hub()
    print(f"[DalamLaut] Models ready in {time.time() - t0:.1f}s (conformal_scale={hub.conformal_scale:.3f})", flush=True)

    t1 = time.time()
    suite = get_or_run_full_suite(force_rerun=args.rerun or args.retrain)
    print(f"[DalamLaut] Full E1-E7 suite completed in {time.time() - t1:.1f}s\n")

    print("=== HYPOTHESIS VERIFICATION (H1-H5) ===")
    for h in suite["hypotheses"]:
        print(f"  {h['id']} [{h['status']:9s}] {h['evidence']}")

    print("\n=== E1 BENCHMARK SUMMARY (100% Argo, 60% Cloud, SCS Test Split) ===")
    print(f"{'Method':25s} {'RMSE':>6s} {'CRPS100':>8s} {'Cov90':>7s} {'Spec<100':>9s} {'MHW_CSI':>8s} {'Inv%':>6s} {'GPU-s':>6s}")
    for m in suite["E1"]["methods"]:
        print(
            f"{m['method_id']:25s} {m['rmse_3d']:6.3f} {m['crps_100m']:8.3f} {m['coverage_90_pct']:6.1f}% "
            f"{m['spectral_ratio_sub100km']:9.2f} {m['mhw_csi_subsurface']:8.3f} {m['density_inversion_cell_pct']:5.2f}% {m['estimated_gpu_sec']:6.2f}"
        )

    print("\n=== E5 PHYDA-OCEAN ABLATIONS ===")
    for ab in suite["E5"]["ablations"]:
        print(
            f"  {ab['ablation_id']:16s} RMSE={ab['rmse_3d']:.3f} CRPS100={ab['crps_100m']:.3f} "
            f"Cov={ab['coverage_90_pct']:5.1f}% CSI={ab['mhw_csi_subsurface']:.3f} Inv={ab['density_inversion_cell_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
