# Decision memo: AutoCreative launch (v1)

**Recommendation: launch AutoCreative on mobile now with a {{holdout_share}} long-term holdout for at least {{holdout_weeks}} weeks; put desktop behind a {{gate_share}} holdout until its own lift is shown; hold CTV; and do not use ML targeting for now.**

*For: VP, Ads. Basis: a {{n_viewers}}-viewer, 4-week randomized test of AI vs human creatives, plus a public real-data benchmark. Transparency: StreamAds and AutoCreative are fictional. All platform data is simulated with known ground truth so the methods can be validated; the uplift section also uses the public Criteo Uplift dataset, whose treatment is ad exposure, not AI creatives. No Google or YouTube data is used. Numbers are generated from `outputs/*.json`.*

## Evidence
- **AI creatives lift conversions overall, and mobile most.** The 4-week conversion lift is **{{lift}}** (95% CI {{lift_lo}} to {{lift_hi}}), against a break-even of {{break_even}} after AI cost and a pre-registered minimum practical lift of {{min_practical}}. On mobile it is **{{mobile_lift}}** (CI {{mobile_lift_lo}} to {{mobile_lift_hi}}), with every guardrail passing.
- **Part of the lift is novelty.** Weekly lift is noisy (week 1 {{wk1_lift}}, week 4 {{wk4_lift}}), so the long-run ("steady-state") lift comes from a decay model. On mobile it is **{{lp_tau_min}}–{{lp_tau_max}}** across all plausible decay rates, comfortably above mobile's break-even of {{lp_break_even}}. Individual CIs are wide, though (lowest bound {{lp_ci_low_min}}). *Simulation check:* the headline 4-week lift ({{naive}}) overstated the true steady state ({{true_ss}}) by **{{overstate_rel}}**. Read today's lift as an upper bound.
- **Desktop is not proven.** These are observed data only. Its own 4-week lift is **{{desk_lift}}** (CI {{desk_lift_lo}} to {{desk_lift_hi}}), against a desktop break-even of {{desk_be}} given its AI cost and conversion rate. The point estimate is below break-even, and the CI allows both a loss and a gain. Skip rate and watch time pass, but negative feedback is inconclusive ({{desk_negfb}}, CI {{desk_negfb_lo}} to {{desk_negfb_hi}} against a +{{gr_negfb_thr}} limit). That does not justify a full launch. A gated launch with a large holdout answers the question at scale.
- **CTV should not launch.** Its steady-state lift is {{ctv_tau_min}} to {{ctv_tau_max}} across decay rates, a coin flip on clearing break-even (P = {{ctv_p_be}}). CTV skip rate rises **{{ctv_skip}}** (CI {{ctv_skip_lo}} to {{ctv_skip_hi}}) against a {{skip_thr}} limit, a confirmed guardrail breach.
- **Overall guardrails hold, but negative feedback is close to its limit.** It rises {{gr_negfb}} (CI {{gr_negfb_lo}} to {{gr_negfb_hi}}) against a +{{gr_negfb_thr}} limit. Skip rate ({{gr_skip}}) and organic watch time ({{gr_organic}}) pass.
- **A simple segment rule beats ML targeting.** *Simulation check:* "Everyone except CTV" earns **{{rule_share}}** of the profit of perfect targeting, versus {{ml_share}} for the best honest ML policy. Viewer-level models cannot be told apart from random ranking at this effect size. On real Criteo data, by contrast, models rank users well (top-10% uplift is {{cri_u10_over_ate}} the average).

## Business impact
- **4-week test, including novelty:** **{{profit_4wk}}** incremental profit per 1M treated viewers after AI cost (CI {{profit_4wk_lo}} to {{profit_4wk_hi}}). That is about {{incr_conv_per_1m}} extra conversions. At the steady-state lift, the same population earns {{ss_profit_min}}–{{ss_profit_max}}.
- **Mobile at steady state:** **{{lp_profit_min}}–{{lp_profit_max}}** per 1M mobile viewers per 4 weeks. The widest CI runs from {{lp_profit_lo}} to {{lp_profit_hi}}, so a loss is unlikely but not ruled out, which is why the holdout stays. The holdout forgoes {{holdout_share}} of the mobile gain. The desktop holdout costs little, because desktop's expected gain is near zero.

## Answers
- **Roll out to all inventory?** No. CTV gains about nothing and breaches the skip-rate guardrail.
- **Only a segment?** Yes. Launch fully on mobile ({{lp_share}} of viewers). Desktop ({{desk_share}}) gets a gated launch: {{gate_share}} of desktop viewers stay on human creatives. That share is the smallest that detects the {{min_practical}} target (MDE {{gate_mde}}, {{gate_power}} power); a 20% holdout would give {{gate_mde_20}}.
- **Run longer or stop?** Launch mobile now and keep measuring. Four weeks cannot pin down the steady state: mobile's current CI is {{cur_width}} wide. The {{holdout_share}} holdout over weeks 5–8 gives ±{{ho_halfwidth}}, {{ho_gain}} tighter. Its MDE of {{holdout_mde}} is ample against an estimated {{lp_tau_min}}–{{lp_tau_max}}.

## Risks and caveats
- **Simulated data.** The numbers show the method and the decision logic; they are not a forecast for a real product.
- **Fragile decay model.** It fits 3 parameters to 4 weekly points. {{share_at_bound}} of bootstrap fits end at a parameter bound, so we rely on the decay-rate sensitivity range and the holdout, not on the model's own probabilities.
- **Negative feedback** is near its limit overall, and inconclusive on desktop. Criteo results carry over as a method, not as magnitudes.

## Next steps and holdout readout (weeks 5–8 after launch)
- **Mobile.** Reverse the launch if the lift CI lies entirely below break-even ({{lp_break_even}}) or any guardrail shows a confirmed breach. Extend by 4 weeks if the CI straddles break-even. Confirm, and shrink the holdout, if the lower bound is above break-even and all guardrails pass.
- **Desktop.** Go to full launch if its lift CI lower bound exceeds {{desk_be}} and negative feedback passes. Stop desktop if the CI lies entirely below {{desk_be}} or negative feedback shows a confirmed breach. Otherwise extend.
- **CTV:** redesign the creatives for CTV and re-test them as a separate experiment. Launch only if the skip rate stays under its limit.
- **ML targeting:** revisit when a model's held-out Qini clears the random band and beats the segment rule on validation data.
