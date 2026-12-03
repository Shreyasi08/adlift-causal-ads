"""Simulate the viewer experiment and write simulated data + ground truth; print sanity checks."""

from __future__ import annotations

import argparse
import resource
import sys
import time

import pandas as pd

from adlift.config import load_config
from adlift.data.io import SIMULATED_DIR, write_parquet
from adlift.simulate.ground_truth import GROUND_TRUTH_DIR, write_ground_truth
from adlift.simulate.viewers import sanity_table, simulate_viewer_experiment
from adlift.stats.balance import balance_table

BALANCE_COVARIATES = [
    "device",
    "age_bucket",
    "is_new_viewer",
    "content_affinity",
    "pre_watch_minutes",
    "pre_ad_clicks",
    "pre_converted",
    "ad_frequency",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-viewers", type=int, default=None, help="override viewers.n_viewers")
    parser.add_argument("--inject-srm", action="store_true", help="override viewers.inject_srm")
    args = parser.parse_args()

    pd.set_option("display.width", 160)
    cfg = load_config("sim_config")
    if args.n_viewers is not None:
        cfg["viewers"]["n_viewers"] = args.n_viewers
    if args.inject_srm:
        cfg["viewers"]["inject_srm"] = True
    t0 = time.perf_counter()
    sim = simulate_viewer_experiment(cfg)
    elapsed_sim = time.perf_counter() - t0

    write_parquet(sim.viewers, SIMULATED_DIR / "viewers.parquet")
    write_parquet(sim.panel, SIMULATED_DIR / "viewer_week_panel.parquet")
    write_ground_truth(sim.truth, GROUND_TRUTH_DIR)
    elapsed = time.perf_counter() - t0

    v = sim.viewers
    print(
        f"\nViewers: {len(v):,} (treated share {v.treatment.mean():.4f}); "
        f"panel rows: {len(sim.panel):,}; "
        f"SRM drop: {sim.n_dropped_srm:,} (inject_srm={cfg['viewers']['inject_srm']})"
    )

    print("\n== Observed rates by device x arm (4-week totals) ==")
    tab = sanity_table(v)
    print(tab.round(4).to_string())

    print("\n== Sanity ranges (control arm) ==")
    ctrl = v[v.treatment == 0]
    observed = {
        "ctr": ctrl.clicks.sum() / ctrl.impressions.sum(),
        "conversion_rate_4wk": ctrl.converted.mean(),
        "skip_rate": ctrl.skips.sum() / ctrl.impressions.sum(),
        "vtr": ctrl.completed_views.sum() / ctrl.impressions.sum(),
    }
    for k, (lo, hi) in cfg["viewers"]["sanity_ranges"].items():
        status = "PASS" if lo <= observed[k] <= hi else "FAIL"
        print(f"  {k:<20} {observed[k]:.4f}  in [{lo}, {hi}]  {status}")

    bal = balance_table(v, BALANCE_COVARIATES)
    print(
        f"\n== Balance: max |SMD| = {bal.smd.abs().max():.4f} over {len(bal)} covariate levels =="
    )

    print("\n== TRUE population effect on conversion (ground truth) ==")
    print(sim.truth.ate_by_week.round(5).to_string(index=False))

    print("\n== TRUE relative lift by segment ==")
    seg = sim.truth.ate_by_segment
    seg = seg[seg.horizon.isin(["week_1", "week_4", "steady_state", "total_4wk"])]
    piv = seg.pivot_table(
        index=["segment", "value"], columns="horizon", values="lift_rel", sort=False
    )
    print(piv[["week_1", "week_4", "steady_state", "total_4wk"]].round(4).to_string())

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / 1e9 if sys.platform == "darwin" else peak / 1e6  # bytes on macOS, KB on Linux
    print(
        f"\nSimulation {elapsed_sim:.1f}s, total incl. writes {elapsed:.1f}s, "
        f"peak memory {peak_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
