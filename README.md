# adlift — Measuring the Impact of AI-Generated Video Ad Creatives

> **Transparency:** StreamAds and AutoCreative are fictional. All platform data is simulated with known ground truth so estimators can be validated. The uplift section also uses the public Criteo Uplift dataset, whose "treatment" is ad exposure (not AI creatives). No Google or YouTube data is used.

Status: **Phase 1 — M0 (setup), M1 (viewer simulator), M2 (experiment design), M3 (viewer A/B test), M4 (novelty & fatigue) and M5a (uplift on simulated data) complete.** See `PRD.md` for the full plan.

## Setup
```
make setup   # uv sync --all-extras (Python 3.11)
make test
make sim     # simulate 3.3M viewers -> data/simulated/, data/ground_truth/
make design  # power analysis -> outputs/power_analysis.json, reports/experiment_design.md
make analyze # M3 A/B test, M4 novelty/fatigue, M5a uplift -> outputs/{viewer_ab,novelty,uplift}_results.json, reports/figures/m3_*/m4_*/m5_*.png (~8 min; --step m3|m4|m5a)
```

## Roadmap
| Phase | Scope | Status |
|---|---|---|
| 1 — Apply-ready | M0–M7 | M0–M4, M5a done |
| 2 — Causal depth | M8–M10 | not started |
| 3 — Polish | M11–M12 | not started |

## Notes on methods and dependencies
- **Uplift learners.** S-, T- and X-learners are small own implementations on LightGBM (`src/adlift/uplift/learners.py`), so the exact estimator is visible and unit-tested. The causal forest is EconML `CausalForestDML`. causalml is installed (the `uplift` extra) but not used for estimation. Tested with econml 0.17.0, lightgbm 4.7.0, scikit-uplift 0.5.1 and shap 0.51.0. No version conflicts arose, so nothing is pinned.
