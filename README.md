# adlift — Measuring the Impact of AI-Generated Video Ad Creatives

> **Transparency:** StreamAds and AutoCreative are fictional. All platform data is simulated with known ground truth so estimators can be validated. The uplift section also uses the public Criteo Uplift dataset, whose "treatment" is ad exposure (not AI creatives). No Google or YouTube data is used.

Status: **Phase 1 — M0 (setup), M1 (viewer simulator), M2 (experiment design), M3 (viewer A/B test) and M4 (novelty & fatigue) complete.** See `PRD.md` for the full plan.

## Setup
```
make setup   # uv sync --all-extras (Python 3.11)
make test
make sim     # simulate 3.3M viewers -> data/simulated/, data/ground_truth/
make design  # power analysis -> outputs/power_analysis.json, reports/experiment_design.md
make analyze # M3 viewer A/B test + M4 novelty/fatigue -> outputs/{viewer_ab,novelty}_results.json, reports/figures/m3_*.png, m4_*.png (~3 min; --step m3|m4)
```

## Roadmap
| Phase | Scope | Status |
|---|---|---|
| 1 — Apply-ready | M0–M7 | M0–M4 done |
| 2 — Causal depth | M8–M10 | not started |
| 3 — Polish | M11–M12 | not started |
