"""Headline-number registry: path resolution, formatting, and that every spec entry resolves."""

import pytest

from adlift.data.io import OUTPUTS_DIR
from adlift.headline import SPEC, collect, fmt_value, headline_markdown, load_outputs, resolve
from adlift.reporting import render_template


def test_resolve_dicts_lists_and_selectors() -> None:
    obj = {"a": {"rows": [{"k": "x", "v": 1, "w": [5, 6]}, {"k": "y", "v": 2.5}]}}
    assert resolve(obj, "a.rows[k=y].v") == 2.5
    assert resolve(obj, "a.rows[k=x,v=1].w[1]") == 6
    assert resolve(obj, "a.rows[0].k") == "x"
    with pytest.raises(KeyError):
        resolve(obj, "a.rows[k=z].v")


def test_fmt_value() -> None:
    assert fmt_value(0.0401, "spct2") == "+4.01%"
    assert fmt_value(-0.008, "spct1") == "−0.8%"
    assert fmt_value(0.0300447, "spp2") == "+3.00 pp"
    assert fmt_value(-5850.9, "usd") == "−$5,851"
    assert fmt_value(0.0099745, "usdm") == "$9,974"
    assert fmt_value(0.981, "share0") == "98%"
    assert fmt_value(6.10, "x1") == "6.1×"
    assert fmt_value(1.76e-4, "e4") == "1.76e-4"
    assert fmt_value(3300000, "int") == "3,300,000"


def test_keys_unique() -> None:
    keys = [n.key for n in SPEC]
    assert len(keys) == len(set(keys))


@pytest.mark.skipif(
    not (OUTPUTS_DIR / "uplift_results.json").exists(), reason="pipeline outputs not generated"
)
def test_every_number_resolves_and_templates_render() -> None:
    raw, fmt = collect(load_outputs())
    assert set(fmt) == {n.key for n in SPEC}
    md = headline_markdown(fmt)
    assert "| Source file | Field |" in md
    from adlift.config import PROJECT_ROOT

    for tpl in (PROJECT_ROOT / "reports" / "templates").glob("*.md"):
        if tpl.name == "experiment_design.md":  # rendered by run_design with its own values
            continue
        render_template(tpl.read_text(), fmt)  # raises KeyError on any unknown placeholder
