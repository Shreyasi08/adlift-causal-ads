# Simulation assumptions

> **All values are illustrative.** StreamAds and AutoCreative are fictional; no real platform data informed these numbers. They are chosen to be plausible in order of magnitude and to create the analytical situations the project needs to demonstrate (novelty decay, heterogeneity, a harmful segment, realistic power constraints). Every value lives in `config/sim_config.yaml`; this document explains each one. Calibrated quantities (effect scales, realised lifts) are written by the pipeline to `data/ground_truth/calibration.json` and are not typed here.

Seed: `seed: 20260101`. Independent RNG streams for population, SRM bug, and outcomes are spawned from it (`numpy.random.SeedSequence`), so toggling `inject_srm` changes nothing except the dropped rows.

## 1. Viewer experiment design

| Parameter | Value | Rationale |
|---|---|---|
| `n_viewers` | set by the M2 power analysis | The CUPED-adjusted sample size needed to detect the +2% minimum practical lift, plus a small buffer. The derivation is in `reports/experiment_design.md`. It can be overridden with `python pipelines/run_simulation.py --n-viewers N`; tests use 20k–200k. |
| `n_weeks` | 4 | PRD: long enough to observe novelty decay. |
| `pre_period_weeks` | 4 | Provides CUPED covariates over a window equal to the test length. |
| `assignment.treatment_share` | 0.5 | Standard 50/50 split maximises power for a fixed N. |
| `assignment.method` | hash | SplitMix64 hash of `viewer_id XOR seed`, as production systems do; assignment is stable across re-runs. |
| `inject_srm` | false | Off by default. When on, it simulates a logging bug. |
| `srm.device`, `srm.drop_fraction` | ctv, 0.10 | Drops 10% of *treated* CTV viewers. This is a plausible bug (e.g. a new player SDK) that is device-specific, so SRM is far easier to see within the CTV slice than overall. |

## 2. Viewer features

| Parameter | Value | Rationale |
|---|---|---|
| `device` | mobile 60%, desktop 25%, CTV 15% | Mobile-first video consumption with a growing TV-screen share. |
| `age_bucket` | 18–24 20%, 25–34 27%, 35–44 22%, 45–54 16%, 55+ 15% | Young-skewed online video audience. |
| `is_new_viewer` | 20% | Accounts < 30 days old. |
| `new_viewer_observed_pre_share` | 0.5 | New accounts exist for only part of the pre-period, so their pre-period covariates are weaker. This deliberately makes CUPED less effective for new viewers. |
| `n_countries`, `country_zipf_exponent` | 30, 1.1 | A few large markets and a long tail. Country has no effect on outcomes in Phase 1. |
| `content_affinity` | gaming 18, music 18, education 12, lifestyle 20, news 14, sports 18 (%) | Roughly even spread over six content categories. |
| `pre_watch_minutes` | lognormal(μ=5.0, σ=0.8), 4-week total | Median ≈ 148 min / 4 weeks (~37 min/week) with a heavy right tail. This gives the heavy-tailed organic watch-time metric. |
| `ad_frequency.base_per_week` | 8 | Expected ad impressions/week for the median viewer. |
| `ad_frequency.watch_minutes_elasticity` | 0.35 | Ad load grows sub-linearly with watch time because of frequency caps. |
| `heavy_viewer_quantile` | 0.75 | The top 25% by watch time are "heavy viewers". |
| `click_propensity_sigma` | 0.5 | Viewer random effect on the click logit. Persistent individual differences make `pre_ad_clicks` predictive (CUPED). |
| `conversion_propensity_sigma` | 0.5 | Mean-one lognormal heterogeneity in P(conversion \| click). |

**Pre-period covariates.** These are drawn from the same latent parameters as the test period:
- `pre_impressions ~ Poisson(m · weeks_observed)`.
- `pre_ad_clicks ~ Binomial(pre_impressions, p_click)`.
- `pre_converted ~ Bernoulli(P(≥1 conversion over observed weeks))`.

They are therefore valid CUPED covariates, because they are unaffected by treatment.

## 3. Baseline (control) outcome model

Per viewer *i* and week *t*:

- impressions ~ Poisson(mᵢ)
- clicks ~ Binomial(impressions, pᵢ)
- click-conversions ~ Binomial(clicks, qᵢ)
- direct conversion ~ Bernoulli(dᵢ)

Because Poisson thinning keeps clicks Poisson(mᵢpᵢ), the weekly conversion probability has the closed form **P = 1 − exp(−m·p·q)·(1 − d)**. Ground truth is therefore exact rather than Monte-Carlo.

| Parameter | Value | Rationale |
|---|---|---|
| `ctr_by_device` | mobile 0.9%, desktop 0.7%, CTV 0.4% | These are typical video-ad CTRs. After the viewer random effect they give an overall control CTR of ~0.9%. CTV ads are rarely clickable from the couch, and mobile has the highest click-through. |
| `skip_rate_by_device` | mobile 45%, desktop 40%, CTV 25% | Skippable in-stream ads are skipped often on mobile. Skipping on a TV remote takes more effort. |
| `vtr_by_device` | mobile 35%, desktop 40%, CTV 60% | Lean-back TV viewing completes more ads. Skip, complete and "neither" (abandon) are drawn as a multinomial. |
| `conversion_given_click` | 8% | "Conversion" is a broad advertiser action (visit, sign-up, install). Together with ~8 impressions/week and ~0.9% CTR, this gives a **~2.5% four-week control conversion rate** (~0.64%/week). That is realistic for video ads, and it is the reason the test needs millions of viewers (see the M2 power analysis). |
| `direct_conversion_share` | 0.10 | View-through conversions ≈ 10% of click-driven ones. They provide the PRD's "small direct effect" channel. |
| `negative_feedback_per_1k` | 0.8 | Hide/report events are rare. |
| `organic_minutes_weekly_noise_sigma` | 0.5 | Week-to-week variation around each viewer's watch rate. |
| — | no time trend | Baseline rates are constant across the 4 weeks. Any week-over-week change in lift is therefore treatment dynamics, not seasonality. |

## 4. Treatment effect (ground truth)

AutoCreative adds **τᵢₜ** to the click logit and multiplies the direct-conversion probability by exp(τᵢₜ):

τᵢₜ = h(xᵢ) · [ s_∞ + (s₀ − s_∞) · exp(−λᵢ (t − 1)) ],   λᵢ = λ · (1 + r · multᵢ · mᵢ)

| Parameter | Value | Rationale |
|---|---|---|
| `target_rel_lift_week1` | +6.0% | PRD: population relative lift in weekly conversion rate in week 1. The scale s₀ is solved numerically (Brent's method) so this target is hit exactly. |
| `target_rel_lift_steady_state` | +2.5% | PRD: long-run lift once novelty has worn off. The scale s_∞ is solved the same way. |
| `novelty_lambda` (λ) | 0.7 | About half the novelty premium is gone after one week. Weeks 2–4 then land at roughly +3.8%, +3.0% and +2.7%. |
| `fatigue.rate` (r) | 0.03 | **Frequency fatigue.** The novelty premium decays faster the more (expected) exposures a viewer has accumulated: exp(−λ·r·mult·mᵢ·(t−1)) is a decay in cumulative exposures mᵢ(t−1). Fatigue erodes the premium but not the steady-state lift; see §6 for this explicit assumption. |
| `fatigue.heavy_viewer_multiplier` | 2.0 | Heavy viewers fatigue twice as fast per exposure. |
| `heterogeneity.device` | mobile 1.3, desktop 0.5, CTV 0.2 | AI creatives are tuned for short vertical/mobile formats and translate poorly to the big screen. |
| `heterogeneity.age` | 18–34 1.4, 35–44 1.0, 45–54 0.8, 55+ 0.7 | Younger audiences respond more to fast-paced, trend-style AI creative. |
| `heterogeneity.new_viewer` | 1.5 | New viewers have no ad-blindness to the existing human creatives. |
| `heterogeneity.affinity` | gaming 1.3, lifestyle 1.3, others 1.0 | These are visually driven verticals where generated variants add the most. |
| `overrides.desktop_45plus` | 0.0 | **No effect.** A segment where launching only adds cost. |
| `overrides.ctv_55plus` | −1.5 | **Harmful.** AI creatives underperform on TV for older viewers (uncanny or low-quality on a large screen). This makes a "launch to segment" recommendation meaningful. |
| `skip_effect_by_device` | mobile −3 pp, desktop 0, CTV +3 pp | VTR moves by the opposite amount. This feeds the skip-rate guardrail, which fails on CTV. |
| `negative_feedback_rel` | +3% | Mild "AI-content" aversion. It is below the +5% guardrail threshold in `analysis_config.yaml`. |
| `organic_minutes_rel` | 0 | No true effect on organic watch time, so the guardrail should pass. |

The heterogeneity weights multiply (device × age × new × affinity). The two overrides then replace the product for their cells. Effects are additive on the logit scale, so the realised *relative* lift also varies with baseline rates.

**Ground truth saved** (`data/ground_truth/`, never read by estimation code):
- `viewer_true_tau.parquet`: per-viewer h, logit effects, `true_tau_week{1..4}`, `true_tau_inf` and `true_tau_total`. These are absolute changes in P(≥1 conversion) per week, at steady state, and over the 4-week window.
- `ate_by_week.parquet`: population p0, p1, ATE and relative lift for each week, the steady state and the 4-week total.
- `ate_by_segment.parquet`: the same, by device, age, new/returning, affinity, heavy viewer and device×age.
- `calibration.json`: the solved scales and achieved lifts.

## 5. Sanity ranges (M1 acceptance, control arm)

CTR 0.8–1.0%, 4-week conversion 2–3%, skip rate 15–55%, VTR 25–70%. `make sim` prints PASS/FAIL for each.

## 6. Explicit modelling assumption: fatigue erodes only the novelty component

The effect has two parts: a **novelty premium** (s₀ − s_∞)·exp(−λᵢ(t − 1)) and a **steady-state** part s_∞. Frequency fatigue (λᵢ rising with expected cumulative exposures) acts **only on the novelty premium**. Heavy and frequent viewers lose the "new creative" boost faster, but every viewer converges to the same steady-state lift h(x)·s_∞.

Why this is the assumption:
- AutoCreative's value proposition is that it keeps generating fresh variants. Creative-level wear-out is therefore offset by rotation, while the novelty of the *AI style itself* wears off.
- It gives a well-defined steady-state estimand (`true_tau_inf`), which M4 estimates and M10's revenue forecast uses.

The alternative would be fatigue that also drives the steady state toward zero or below, e.g. without creative refresh. That would make the long-run lift depend on exposure history, and steady-state lift would then be an optimistic upper bound. M4 discusses this caveat. It is a one-line change in `ground_truth.tau_logit` if it ever needs testing.

## 7. Known simplifications

- Country, tenure and seasonality have no effect on outcomes in Phase 1.
- Fatigue uses *expected* cumulative exposures (mᵢ·(t−1)) so that τ(x, t) is a deterministic function of covariates. Realised exposures still vary, and they correlate with the expected values for the M4 exposure-bucket analysis.
- The same heterogeneity shape h(x) governs both the novelty and steady-state effects.
- No interference between viewers (SUTVA holds here). Auction interference is studied separately in Phase 3.

## 8. Analysis-side cost assumptions (`config/analysis_config.yaml`, illustrative)

| Parameter | Value | Rationale |
|---|---|---|
| `revenue_per_conversion` | $12 | Platform revenue attributable to one incremental advertiser conversion. |
| `ai_serving_cost_per_1k_impressions` | $0.05 | Extra inference and transcoding cost of serving AI variants. |
| `ai_cost_per_creative` | $0.50 | Generation cost per AI creative variant. |
| `impressions_per_creative` | 50,000 | A variant is served about this many times before rotation, so generation adds ≈ $0.01 per 1k impressions. |

Replaces M0's `creatives_per_viewer_week: 0.02`. That parameter charged $0.01 per viewer-week, about five times the steady-state incremental revenue per viewer-week (≈ 0.00016 conversions × $12 ≈ $0.002). It would have made launch unprofitable in every scenario regardless of the experiment. Creative cost scales with impressions served, not with viewers, so it is now amortised per impression. Total AI cost is ≈ $0.06 per 1k impressions.
