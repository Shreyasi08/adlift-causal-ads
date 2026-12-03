# Decision memo: AutoCreative launch (v1)

**Recommendation: launch AutoCreative to mobile and desktop inventory, hold CTV, run a 5% long-term holdout for at least 8 weeks, and do not use ML targeting for now.**

*For: VP, Ads. Basis: a 3,300,000-viewer, 4-week randomized test of AI vs human creatives, plus a public real-data benchmark. Transparency: StreamAds and AutoCreative are fictional. All platform data is simulated with known ground truth so the methods can be validated; the uplift section also uses the public Criteo Uplift dataset, whose treatment is ad exposure, not AI creatives. No Google or YouTube data is used. Numbers are generated from `outputs/*.json`.*

## Evidence
- **AI creatives lift conversions.** The 4-week conversion lift is **+4.01%** (95% CI 2.62% to 5.40%). Break-even after AI cost is 0.65%, and our pre-registered minimum practical lift is 2%. The whole CI clears both.
- **Part of the lift is novelty, so the long-run gain is smaller and less certain.** Weekly lift is noisy (week 1 +5.4%, week 4 +5.3%), so the long-run ("steady-state") lift comes from a decay model. Across every plausible decay rate, that model puts it at **3.45%–3.86%** for the launch devices (pooled with CTV: 2.68%–3.68%). That clears break-even, but each individual CI is wide (lowest bound −1.2%). *Simulation check:* with the true answer known, the headline 4-week lift (+4.00%) overstated the true steady state (2.50%) by **60%**. Read today's lift as an upper bound.
- **CTV should not launch.** Its steady-state lift is −7.7% to +0.8% across decay rates. At the pooled decay rate it is +0.5% (CI −5.3% to 6.6%), a coin flip on clearing break-even (P = 0.49). CTV skip rate also rises **+3.00 pp** (CI 2.96 pp to 3.05 pp) against a 1 pp limit, a confirmed guardrail breach.
- **The other guardrails hold, but negative feedback is close to its limit.** Skip rate −1.36 pp and organic watch time +0.11% pass. Negative feedback rises +3.05% (CI 1.70% to 4.41%) against a +5% limit: a pass, but with little room. On desktop alone it is inconclusive (+2.9%, CI 0.2% to 5.6%).
- **A simple rule beats ML targeting.** *Simulation check:* "Everyone except CTV" earns **98%** of the profit of perfect targeting. Treating everyone earns 95%, and the best honest ML policy earns 84%. Viewer-level models cannot be told apart from random ranking at this effect size. On real Criteo data they can (top-10% uplift is 6.1× the average), so ML targeting is worth revisiting once effects are larger.

## Business impact
- The 4-week test measured **$10,729** incremental profit per 1M treated viewers after AI cost (CI $6,500 to $14,958), about 1,061 extra conversions. Break-even is $0.
- At the steady-state lift, launch devices earn **$9,474–$10,850** per 1M viewers per 4 weeks. The widest CI across decay rates runs from −$5,851 to $25,038, so a loss is unlikely but not ruled out. That residual risk is why we keep the holdout. The holdout itself forgoes 5% of the gain.

## Answers
- **Roll out to all inventory?** No. CTV gains about nothing and breaches the skip-rate guardrail.
- **Only a segment?** Yes: mobile and desktop, about 85% of viewers. Mobile carries the effect (+5.9% over 4 weeks, CI 4.2% to 7.6%). Desktop is the weakest part of the case. Its own lift is −0.8% (CI −3.6% to 2.0%), so the holdout must read desktop separately.
- **Run longer or stop?** Launch now and keep measuring. Four weeks cannot pin down the steady state: the current CI is 25.3 pp wide. A 5% holdout measured in weeks 5–8 gives ±1.26 pp, 10× tighter (MDE 1.80%).

## Risks and caveats
- **Simulated data.** The numbers show the method and the decision logic; they are not a forecast for a real product.
- **Fragile decay model.** It fits 3 parameters to 4 weekly points. 44% of bootstrap fits end at a parameter bound, so we rely on the decay-rate sensitivity range and the holdout, not on the model's own probabilities.
- **Watch items.** Negative feedback is near its limit, and the desktop case is thin. Criteo results carry over as a method, not as magnitudes.

## Next steps and holdout readout (launch devices, weeks 5–8)
- **Reverse the launch** if the holdout's steady-state lift CI lies entirely below break-even (0.60%), or if any guardrail shows a confirmed breach on a launched device. Drop desktop alone if its CI lies entirely below break-even.
- **Extend** the holdout by 4 weeks if the CI straddles break-even.
- **Confirm** if the CI's lower bound is above break-even and all guardrails pass. The holdout can then shrink.
- **CTV:** redesign the creatives for CTV and re-test them as a separate experiment. Launch only if the skip rate stays under its limit.
- **ML targeting:** revisit when a model's held-out Qini clears the random band and beats the segment rule on validation data.
