"""Render Markdown reports from templates so no result is hand-typed (PRD §9)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


def render_template(template: str, values: dict[str, Any]) -> str:
    """Replace ``{{ key }}`` placeholders; raise ``KeyError`` listing any missing keys."""
    missing = sorted({k for k in _PLACEHOLDER.findall(template) if k not in values})
    if missing:
        raise KeyError(f"template placeholders without values: {missing}")
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def render_file(template_path: Path, out_path: Path, values: dict[str, Any]) -> None:
    """Render ``template_path`` with ``values`` and write it to ``out_path``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_template(template_path.read_text(), values))
