# adlift — Measuring the Impact of AI-Generated Video Ad Creatives

> **Transparency:** StreamAds and AutoCreative are fictional. All platform data is simulated with known ground truth so estimators can be validated. The uplift section also uses the public Criteo Uplift dataset, whose "treatment" is ad exposure (not AI creatives). No Google or YouTube data is used.

Status: **Phase 1 — M0 (setup), M1 (viewer simulator), M2 (experiment design), M3 (viewer A/B test), M4 (novelty & fatigue) M5a (uplift on simulated data) and M5b (uplift on Criteo) complete.** See `PRD.md` for the full plan.

## Setup
```
make setup   # uv sync --all-extras (Python 3.11)
make test
make sim     # simulate 3.3M viewers -> data/simulated/, data/ground_truth/
make design  # power analysis -> outputs/power_analysis.json, reports/experiment_design.md
make analyze # M3 A/B test, M4 novelty/fatigue, M5a/M5b uplift -> outputs/{viewer_ab,novelty,uplift}_results.json, reports/figures/m3_*/m4_*/m5_*.png (~11 min; --step m3|m4|m5a|m5b)
```

## Roadmap
| Phase | Scope | Status |
|---|---|---|
| 1 — Apply-ready | M0–M7 | M0–M5 done |
| 2 — Causal depth | M8–M10 | not started |
| 3 — Polish | M11–M12 | not started |

## Notes on methods and dependencies
- **Uplift learners.** S-, T- and X-learners are small own implementations on LightGBM (`src/adlift/uplift/learners.py`), so the exact estimator is visible and unit-tested. The causal forest is EconML `CausalForestDML`. causalml is installed (the `uplift` extra) but not used for estimation. Tested with econml 0.17.0, lightgbm 4.7.0, scikit-uplift 0.5.1 and shap 0.51.0. No version conflicts arose, so nothing is pinned.

## Data: Criteo Uplift Prediction Dataset
- **Citation:** Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift Modeling.* AdKDD @ KDD 2018. Dataset v2.1, 13,979,592 rows.
- **License:** Creative Commons BY-NC-SA 4.0 (Criteo AI Lab): non-commercial use, with attribution, share-alike. The raw data is not redistributed here. `make analyze` downloads it to `data/raw/criteo/` (git-ignored).
- **Download:** `src/adlift/data/criteo.py` calls `sklift.datasets.fetch_criteo` first. When this was built (Dec 2026), that function's S3 URL and the go.criteo.net link both returned 404, so the loader falls back to Criteo's official Hugging Face copy of the same v2.1 file (`criteo/criteo-uplift`). It checks the row count and caches a float32/int8 parquet (~100 MB). The source actually used is recorded in `outputs/uplift_results.json`.
- **Scope:** the Criteo "treatment" is randomized eligibility for ad exposure, not an AI creative. It is a separate ad-incrementality case study with anonymized features.
