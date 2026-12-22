"""Export the full wrangled soccer tracking DataFrame to a CSV file."""

from __future__ import annotations

import argparse
from pathlib import Path

from position_wranger import DATA_DIR, DEFAULT_PICKLE_FILES, load_tracking_dataframe

DEFAULT_OUTPUT_CSV = DATA_DIR / "soccer_tracking_data.csv"


def export_to_csv(
    output_path: Path | str = DEFAULT_OUTPUT_CSV,
    pkl_paths: list[Path] | None = None,
    normalize: bool = False,
) -> Path:
    """Load tracking pickle files and export the combined DataFrame to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = load_tracking_dataframe(pkl_paths or DEFAULT_PICKLE_FILES, normalize=normalize)
    df.to_csv(out, index=False)
    print(f"Exported {len(df):,} rows x {len(df.columns)} columns to {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the combined soccer tracking DataFrame to CSV."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Destination CSV path (default: {DEFAULT_OUTPUT_CSV.name}).",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize coordinates to roughly [-1, +1] before exporting.",
    )
    args = parser.parse_args()
    export_to_csv(output_path=args.output, normalize=args.normalize)


if __name__ == "__main__":
    main()
