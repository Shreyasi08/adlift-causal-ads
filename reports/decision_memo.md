# Decision memo: AutoCreative launch (v1)

**Recommendation: launch AutoCreative on mobile now with a 5% long-term holdout for at least 8 weeks; put desktop behind a 30% holdout until its own lift is shown; hold CTV; and do not use ML targeting for now.**

*For: VP, Ads. Basis: a 3,300,000-viewer, 4-week randomized test of AI vs human creatives, plus a public real-data benchmark. Transparency: StreamAds and AutoCreative are fictional. All platform data is simulated with known ground truth so the methods can be validated; the uplift section also uses the public Criteo Uplift dataset, whose treatment is ad exposure, not AI creatives. No Google or YouTube data is used. Numbers are generated from `outputs/*.json`.*

## Evidence
- **AI creatives lift conversions overall, and mobile most.** The 4-week conversion lift is **+4.01%** (95% CI 2.62% to 5.40%), against a break-even of 0.65% after AI cost and a pre-registered minimum practical lift of 2%. On mobile it is **+5.9%** (CI 4.2% to 7.6%), with every guardrail passing.
- **Part of the lift is novelty.** Weekly lift is noisy (week 1 +5.4%, week 4 +5.3%), so the long-run ("steady-state") lift comes from a decay model. On mobile it is **4.84%–5.40%** across all plausible decay rates, comfortably above mobile's break-even of 0.56%. Individual CIs are wide, though (lowest bound −0.4%). *Simulation check:* the headline 4-week lift (+4.00%) overstated the true steady state (2.50%) by **60%**. Read today's lift as an upper bound.
- **Desktop is not proven.** These are observed data only. Its own 4-week lift is **−0.8%** (CI −3.6% to 2.0%), against a desktop break-even of 0.71% given its AI cost and conversion rate. The point estimate is below break-even, and the CI allows both a loss and a gain. Skip rate and watch time pass, but negative feedback is inconclusive (+2.9%, CI 0.2% to 5.6% against a +5% limit). That does not justify a full launch. A gated launch with a large holdout answers the question at scale.
- **CTV should not launch.** Its steady-state lift is −7.7% to +0.8% across decay rates, a coin flip on clearing break-even (P = 0.49). CTV skip rate rises **+3.00 pp** (CI 2.96 pp to 3.05 pp) against a 1 pp limit, a confirmed guardrail breach.
- **Overall guardrails hold, but negative feedback is close to its limit.** It rises +3.05% (CI 1.70% to 4.41%) against a +5% limit. Skip rate (−1.36 pp) and organic watch time (+0.11%) pass.
- **A simple segment rule beats ML targeting.** *Simulation check:* "Everyone except CTV" earns **98%** of the profit of perfect targeting, versus 84% for the best honest ML policy. Viewer-level models cannot be told apart from random ranking at this effect size. On real Criteo data, by contrast, models rank users well (top-10% uplift is 6.1× the average).

## Business impact
- **4-week test, including novelty:** **$10,729** incremental profit per 1M treated viewers after AI cost (CI $6,500 to $14,958). That is about 1,061 extra conversions. At the steady-state lift, the same population earns $6,232–$9,297.
- **Mobile at steady state:** **$15,164–$17,157** per 1M mobile viewers per 4 weeks. The widest CI runs from −$3,334 to $34,496, so a loss is unlikely but not ruled out, which is why the holdout stays. The holdout forgoes 5% of the mobile gain. The desktop holdout costs little, because desktop's expected gain is near zero.

## Answers
- **Roll out to all inventory?** No. CTV gains about nothing and breaches the skip-rate guardrail.
- **Only a segment?** Yes. Launch fully on mobile (60% of viewers). Desktop (25%) gets a gated launch: 30% of desktop viewers stay on human creatives. That share is the smallest that detects the 2% target (MDE 1.80%, 88% power); a 20% holdout would give 2.06%.
- **Run longer or stop?** Launch mobile now and keep measuring. Four weeks cannot pin down the steady state: mobile's current CI is 29.7 pp wide. The 5% holdout over weeks 5–8 gives ±1.51 pp, 10× tighter. Its MDE of 2.15% is ample against an estimated 4.84%–5.40%.

## Risks and caveats
- **Simulated data.** The numbers show the method and the decision logic; they are not a forecast for a real product.
- **Fragile decay model.** It fits 3 parameters to 4 weekly points. 44% of bootstrap fits end at a parameter bound, so we rely on the decay-rate sensitivity range and the holdout, not on the model's own probabilities.
- **Negative feedback** is near its limit overall, and inconclusive on desktop. Criteo results carry over as a method, not as magnitudes.

## Next steps and holdout readout (weeks 5–8 after launch)
- **Mobile.** Reverse the launch if the lift CI lies entirely below break-even (0.56%) or any guardrail shows a confirmed breach. Extend by 4 weeks if the CI straddles break-even. Confirm, and shrink the holdout, if the lower bound is above break-even and all guardrails pass.
- **Desktop.** Go to full launch if its lift CI lower bound exceeds 0.71% and negative feedback passes. Stop desktop if the CI lies entirely below 0.71% or negative feedback shows a confirmed breach. Otherwise extend.
- **CTV:** redesign the creatives for CTV and re-test them as a separate experiment. Launch only if the skip rate stays under its limit.
- **ML targeting:** revisit when a model's held-out Qini clears the random band and beats the segment rule on validation data.
