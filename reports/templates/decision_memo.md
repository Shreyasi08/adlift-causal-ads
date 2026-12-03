# Decision memo: AutoCreative launch (v1)

**Recommendation: launch AutoCreative to mobile and desktop inventory, hold CTV, run a {{holdout_share}} long-term holdout for at least {{holdout_weeks}} weeks, and do not use ML targeting for now.**

*For: VP, Ads. Basis: a {{n_viewers}}-viewer, 4-week randomized test of AI vs human creatives, plus a public real-data benchmark. Transparency: StreamAds and AutoCreative are fictional. All platform data is simulated with known ground truth so the methods can be validated; the uplift section also uses the public Criteo Uplift dataset, whose treatment is ad exposure, not AI creatives. No Google or YouTube data is used. Numbers are generated from `outputs/*.json`.*

## Evidence
- **AI creatives lift conversions.** The 4-week conversion lift is **{{lift}}** (95% CI {{lift_lo}} to {{lift_hi}}). Break-even after AI cost is {{break_even}}, and our pre-registered minimum practical lift is {{min_practical}}. The whole CI clears both.
- **Part of the lift is novelty, so the long-run gain is smaller and less certain.** Weekly lift is noisy (week 1 {{wk1_lift}}, week 4 {{wk4_lift}}), so the long-run ("steady-state") lift comes from a decay model. Across every plausible decay rate, that model puts it at **{{lp_tau_min}}–{{lp_tau_max}}** for the launch devices (pooled with CTV: {{tau_min}}–{{tau_max}}). That clears break-even, but each individual CI is wide (lowest bound {{lp_ci_low_min}}). *Simulation check:* with the true answer known, the headline 4-week lift ({{naive}}) overstated the true steady state ({{true_ss}}) by **{{overstate_rel}}**. Read today's lift as an upper bound.
- **CTV should not launch.** Its steady-state lift is {{ctv_tau_min}} to {{ctv_tau_max}} across decay rates. At the pooled decay rate it is {{ctv_tau}} (CI {{ctv_tau_lo}} to {{ctv_tau_hi}}), a coin flip on clearing break-even (P = {{ctv_p_be}}). CTV skip rate also rises **{{ctv_skip}}** (CI {{ctv_skip_lo}} to {{ctv_skip_hi}}) against a {{skip_thr}} limit, a confirmed guardrail breach.
- **The other guardrails hold, but negative feedback is close to its limit.** Skip rate {{gr_skip}} and organic watch time {{gr_organic}} pass. Negative feedback rises {{gr_negfb}} (CI {{gr_negfb_lo}} to {{gr_negfb_hi}}) against a +{{gr_negfb_thr}} limit: a pass, but with little room. On desktop alone it is inconclusive ({{desk_negfb}}, CI {{desk_negfb_lo}} to {{desk_negfb_hi}}).
- **A simple rule beats ML targeting.** *Simulation check:* "Everyone except CTV" earns **{{rule_share}}** of the profit of perfect targeting. Treating everyone earns {{treat_all_share}}, and the best honest ML policy earns {{ml_share}}. Viewer-level models cannot be told apart from random ranking at this effect size. On real Criteo data they can (top-10% uplift is {{cri_u10_over_ate}} the average), so ML targeting is worth revisiting once effects are larger.

## Business impact
- The 4-week test measured **{{profit_4wk}}** incremental profit per 1M treated viewers after AI cost (CI {{profit_4wk_lo}} to {{profit_4wk_hi}}), about {{incr_conv_per_1m}} extra conversions. Break-even is $0.
- At the steady-state lift, launch devices earn **{{lp_profit_min}}–{{lp_profit_max}}** per 1M viewers per 4 weeks. The widest CI across decay rates runs from {{lp_profit_lo}} to {{lp_profit_hi}}, so a loss is unlikely but not ruled out. That residual risk is why we keep the holdout. The holdout itself forgoes {{holdout_share}} of the gain.

## Answers
- **Roll out to all inventory?** No. CTV gains about nothing and breaches the skip-rate guardrail.
- **Only a segment?** Yes: mobile and desktop, about {{lp_share}} of viewers. Mobile carries the effect ({{mobile_lift}} over 4 weeks, CI {{mobile_lift_lo}} to {{mobile_lift_hi}}). Desktop is the weakest part of the case. Its own lift is {{desk_lift}} (CI {{desk_lift_lo}} to {{desk_lift_hi}}), so the holdout must read desktop separately.
- **Run longer or stop?** Launch now and keep measuring. Four weeks cannot pin down the steady state: the current CI is {{cur_width}} wide. A {{holdout_share}} holdout measured in weeks 5–8 gives ±{{ho_halfwidth}}, {{ho_gain}} tighter (MDE {{holdout_mde}}).

## Risks and caveats
- **Simulated data.** The numbers show the method and the decision logic; they are not a forecast for a real product.
- **Fragile decay model.** It fits 3 parameters to 4 weekly points. {{share_at_bound}} of bootstrap fits end at a parameter bound, so we rely on the decay-rate sensitivity range and the holdout, not on the model's own probabilities.
- **Watch items.** Negative feedback is near its limit, and the desktop case is thin. Criteo results carry over as a method, not as magnitudes.

## Next steps and holdout readout (launch devices, weeks 5–8)
- **Reverse the launch** if the holdout's steady-state lift CI lies entirely below break-even ({{lp_break_even}}), or if any guardrail shows a confirmed breach on a launched device. Drop desktop alone if its CI lies entirely below break-even.
- **Extend** the holdout by 4 weeks if the CI straddles break-even.
- **Confirm** if the CI's lower bound is above break-even and all guardrails pass. The holdout can then shrink.
- **CTV:** redesign the creatives for CTV and re-test them as a separate experiment. Launch only if the skip rate stays under its limit.
- **ML targeting:** revisit when a model's held-out Qini clears the random band and beats the segment rule on validation data.
