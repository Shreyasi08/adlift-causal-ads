"""M6/M7: render the decision memo, README and headline numbers from outputs/*.json.

Numbers come from `adlift.headline`. The wording of the memo and README makes qualitative claims
("the whole CI clears break-even", "CTV breach confirmed", ...). `claim_checks` re-tests each of
them against the data, and rendering fails if any claim no longer holds, so the prose cannot
silently drift from the numbers after a re-run with different settings.
"""

from __future__ import annotations

import sys
from typing import Any

from adlift.config import PROJECT_ROOT
from adlift.data.io import OUTPUTS_DIR
from adlift.headline import collect, headline_markdown, load_outputs, resolve
from adlift.reporting import render_file

TEMPLATES = PROJECT_ROOT / "reports" / "templates"
TARGETS = {
    "decision_memo.md": PROJECT_ROOT / "reports" / "decision_memo.md",
    "README.md": PROJECT_ROOT / "README.md",
}


def claim_checks(raw: dict[str, Any], out: dict[str, Any]) -> list[tuple[str, bool]]:
    """Every qualitative statement in the memo/README, as a testable condition."""
    vab, upl = out["viewer_ab_results"], out["uplift_results"]
    seg = "segment_guardrails.rows[guardrail={},device={}].{}"
    gr = "guardrails.rows[guardrail={}].status"
    return [
        ("primary lift CI clears break-even", raw["lift_lo"] > raw["break_even"]),
        (
            "primary lift CI clears the minimum practical lift",
            raw["lift_lo"] > raw["min_practical"],
        ),
        ("launch-population τ∞ > break-even at every λ", raw["lp_tau_min"] > raw["lp_break_even"]),
        ("pooled τ∞ > break-even at every λ", raw["tau_min"] > raw["break_even"]),
        ("launch-population τ∞ CIs reach below zero (wide)", raw["lp_ci_low_min"] < 0),
        ("naive lift overstates true steady state", raw["overstate_rel"] > 0),
        ("naive lift exceeds τ∞ at every λ ('upper bound')", raw["naive"] > raw["tau_max"]),
        ("CTV τ∞ range straddles zero", raw["ctv_tau_min"] < 0 < raw["ctv_tau_max"]),
        ("CTV P(τ∞ > break-even) is a coin flip", 0.35 < raw["ctv_p_be"] < 0.65),
        (
            "CTV skip-rate breach confirmed",
            resolve(vab, seg.format("skip_rate", "ctv", "breach_confirmed")) is True,
        ),
        ("overall skip rate passes", resolve(vab, gr.format("skip_rate")) == "pass"),
        (
            "overall organic minutes passes",
            resolve(vab, gr.format("organic_watch_minutes")) == "pass",
        ),
        (
            "overall negative feedback passes",
            resolve(vab, gr.format("negative_feedback_per_1k")) == "pass",
        ),
        (
            "negative feedback CI upper bound within 1 pp of its limit",
            raw["gr_negfb_thr"] - 0.01 < raw["gr_negfb_hi"] < raw["gr_negfb_thr"],
        ),
        (
            "desktop negative feedback inconclusive",
            resolve(vab, seg.format("negative_feedback_per_1k", "desktop", "status"))
            == "inconclusive",
        ),
        ("mobile lift CI above zero", raw["mobile_lift_lo"] > 0),
        ("mobile benefits most (CI above desktop's)", raw["mobile_lift_lo"] > raw["desk_lift_hi"]),
        ("desktop lift CI includes zero", raw["desk_lift_lo"] < 0 < raw["desk_lift_hi"]),
        (
            "rule beats treat-all and both ML policies (true profit)",
            raw["rule_share"] > max(raw["treat_all_share"], raw["ml_share"], raw["ml_thr_share"]),
        ),
        (
            "simulated Qini not separable from random",
            not upl["summary"]["simulated"]["qini_separable_from_random"],
        ),
        (
            "Criteo Qini separable from random",
            upl["summary"]["criteo"]["qini_separable_from_random"],
        ),
        (
            "cautionary test-chosen policy has the lowest true profit (winner's curse)",
            raw["pp_ml_caut"] < min(raw["pp_ml_val"], raw["pp_ml_thr"], raw["pp_treat_all"]),
        ),
        ("steady-state profit positive at every λ", raw["lp_profit_min"] > 0),
        ("a loss is not ruled out (lowest CI bound < 0)", raw["lp_profit_lo"] < 0),
        ("holdout tightens the τ∞ CI", raw["ho_gain"] > 1),
    ]


def main() -> None:
    outputs = load_outputs()
    raw, fmt = collect(outputs)
    checks = claim_checks(raw, outputs)
    failed = [c for c, ok in checks if not ok]
    for c, ok in checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {c}")
    if failed:
        sys.exit(f"{len(failed)} narrative claim(s) no longer match the data: {failed}")
    for name, target in TARGETS.items():
        tpl = TEMPLATES / name
        if tpl.exists():
            render_file(tpl, target, fmt)
            print(f"rendered {target.relative_to(PROJECT_ROOT)}")
    (OUTPUTS_DIR / "headline_numbers.md").write_text(headline_markdown(fmt))
    print("wrote outputs/headline_numbers.md")


if __name__ == "__main__":
    main()
