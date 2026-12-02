"""Read raw LeRobot frame tables into pandas.

LeRobot v2.x stores one Parquet file per episode (data/chunk-000/episode_000000.parquet);
v3.0 packs many episodes into each file (data/chunk-000/file-000.parquet). Globbing every
Parquet file under data/ and sorting by (episode_index, frame_index) handles both layouts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_raw_frames(dataset_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(dataset_dir).glob("data/**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Parquet files under {dataset_dir}/data (run `rdp download` first)")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"], kind="stable").reset_index(drop=True)


def stack_vectors(series: pd.Series) -> np.ndarray:
    """Turn a column of fixed-length arrays (one per row) into an (n_rows, dim) float64 matrix."""
    return np.stack(series.to_numpy()).astype(np.float64)
