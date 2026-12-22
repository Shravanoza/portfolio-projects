"""Wrangle soccer tracking pickle files into a DataFrame with human-readable columns.

Data layout (46 coordinate columns per frame at 10 Hz), per Soccer_data_format.md:
- Columns 0-1:   Defending team goalkeeper (x, y)
- Columns 2-21:  Defending team outfield players 1..10 (x, y)
- Columns 22-23: Attacking team goalkeeper (x, y)
- Columns 24-43: Attacking team outfield players 1..10 (x, y)
- Columns 44-45: Ball (x, y)

Coordinates are in meters with pitch center at (0, 0):
- x in roughly [-52.5, +52.5] (attacking team moves left -> right)
- y in roughly [-34.0, +34.0]
"""

from __future__ import annotations

import argparse
import pickle
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLING_HZ = 10.0
X_SCALE_METERS = 52.5
Y_SCALE_METERS = 34.0
NUM_OUTFIELD_PLAYERS = 10
EXPECTED_NUM_COLS = 46

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_PICKLE_FILES = (
    DATA_DIR / "test_data_1.pkl",
    DATA_DIR / "test_data_2.pkl",
)


def build_coordinate_columns() -> list[str]:
    """Return the 46 human-readable coordinate column names in source column order."""
    columns: list[str] = ["defense_goalkeeper_x", "defense_goalkeeper_y"]
    for i in range(1, NUM_OUTFIELD_PLAYERS + 1):
        columns.extend([f"defense_player_{i}_x", f"defense_player_{i}_y"])

    columns.extend(["attack_goalkeeper_x", "attack_goalkeeper_y"])
    for i in range(1, NUM_OUTFIELD_PLAYERS + 1):
        columns.extend([f"attack_player_{i}_x", f"attack_player_{i}_y"])

    columns.extend(["ball_x", "ball_y"])
    return columns


def load_pickle_sequences(pkl_path: Path | str) -> dict[str, np.ndarray]:
    """Load a tracking data pickle (handling Python 2 pickles cleanly)."""
    path = Path(pkl_path)
    with path.open("rb") as f:
        try:
            data = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            data = pickle.load(f, encoding="latin1")

    if not isinstance(data, dict):
        raise TypeError(f"Expected dict in {path}, got {type(data).__name__}")
    return data


def _sequence_sort_key(seq_key: str) -> tuple[int, str]:
    parts = seq_key.rsplit("_", maxsplit=1)
    if len(parts) == 2 and parts[1].isdigit():
        return (int(parts[1]), seq_key)
    return (0, seq_key)


def sequences_to_dataframe(
    sequences: dict[str, np.ndarray],
    dataset_name: str | None = None,
    normalize: bool = False,
) -> pd.DataFrame:
    """Convert a mapping of sequence_n -> (T, 46) arrays into a tidy DataFrame."""
    coord_cols = build_coordinate_columns()
    frames: list[pd.DataFrame] = []

    for seq_id in sorted(sequences.keys(), key=_sequence_sort_key):
        arr = np.asarray(sequences[seq_id], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != EXPECTED_NUM_COLS:
            raise ValueError(
                f"Expected 2D array with {EXPECTED_NUM_COLS} columns for {seq_id}, "
                f"got shape {arr.shape}"
            )

        if normalize:
            arr = arr.copy()
            arr[:, 0::2] /= X_SCALE_METERS
            arr[:, 1::2] /= Y_SCALE_METERS

        seq_df = pd.DataFrame(arr, columns=coord_cols)
        num_rows = len(seq_df)
        seq_df.insert(0, "time_sec", np.arange(num_rows, dtype=np.float32) / SAMPLING_HZ)
        seq_df.insert(0, "frame", np.arange(num_rows, dtype=np.int32))
        seq_df.insert(0, "sequence_id", seq_id)
        if dataset_name is not None:
            seq_df.insert(0, "dataset", dataset_name)
        frames.append(seq_df)

    if not frames:
        meta_cols = (["dataset"] if dataset_name is not None else []) + [
            "sequence_id",
            "frame",
            "time_sec",
        ]
        return pd.DataFrame(columns=meta_cols + coord_cols)

    return pd.concat(frames, ignore_index=True)


def load_tracking_dataframe(
    pkl_paths: Iterable[Path | str] | None = None,
    normalize: bool = False,
) -> pd.DataFrame:
    """Load one or more tracking pickle files into a single DataFrame."""
    paths = [Path(p) for p in (pkl_paths if pkl_paths is not None else DEFAULT_PICKLE_FILES)]
    dfs = [
        sequences_to_dataframe(
            load_pickle_sequences(path),
            dataset_name=path.stem,
            normalize=normalize,
        )
        for path in paths
    ]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load soccer tracking pickle files into a DataFrame with human-readable columns."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        default=list(DEFAULT_PICKLE_FILES),
        help="Pickle files to load (defaults to test_data_1.pkl and test_data_2.pkl).",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize coordinates to roughly [-1, +1] by dividing x by 52.5 and y by 34.0.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (.csv or .parquet) to save the DataFrame.",
    )
    args = parser.parse_args()

    df = load_tracking_dataframe(args.files, normalize=args.normalize)
    print(f"Loaded DataFrame with shape {df.shape}")
    print(f"Datasets: {df['dataset'].value_counts().to_dict()}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())

    if args.output is not None:
        suffix = args.output.suffix.lower()
        if suffix == ".csv":
            df.to_csv(args.output, index=False)
        elif suffix == ".parquet":
            df.to_parquet(args.output, index=False)
        else:
            raise ValueError(f"Unsupported output format '{suffix}'. Use .csv or .parquet.")
        print(f"\nSaved DataFrame to {args.output}")


if __name__ == "__main__":
    main()
 