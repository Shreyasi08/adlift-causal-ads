"""Parquet/JSON I/O and data paths for simulated (observable) data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from adlift.config import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
SIMULATED_DIR = DATA_DIR / "simulated"
RAW_DIR = DATA_DIR / "raw"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to parquet, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_parquet(path: Path) -> pd.DataFrame:
    """Read a parquet file."""
    return pd.read_parquet(path)


def write_json(obj: Any, path: Path) -> None:
    """Write ``obj`` as pretty JSON, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def load_viewer_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the simulated viewer summary and viewer-week panel."""
    return (
        read_parquet(SIMULATED_DIR / "viewers.parquet"),
        read_parquet(SIMULATED_DIR / "viewer_week_panel.parquet"),
    )
