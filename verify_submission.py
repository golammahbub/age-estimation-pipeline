import sys
import numpy as np
import pandas as pd

EXPECTED_ROWS = 96
EXPECTED_COLS = ["Image", "Age"]
AGE_MIN = 1.0
AGE_MAX = 110.0


def verify(csv_path: str) -> None:
    df = pd.read_csv(csv_path)
    assert len(df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(df)}"
    assert list(df.columns) == EXPECTED_COLS, f"Expected columns {EXPECTED_COLS}, got {list(df.columns)}"
    assert df.isna().sum().sum() == 0, "Submission contains NaN/missing values"
    assert df["Image"].astype(str).str.strip().str.len().gt(0).all(), "Empty Image IDs found"

    ages = pd.to_numeric(df["Age"], errors="coerce")
    assert ages.notna().all(), "Non-numeric values found in Age column"
    assert np.isfinite(ages.to_numpy()).all(), "Non-finite values found in Age column"
    assert (ages >= AGE_MIN).all() and (ages <= AGE_MAX).all(), f"Ages out of bounds [{AGE_MIN}, {AGE_MAX}]"

    print(f"PASS: {csv_path} ({len(df)} rows, min={ages.min():.2f}, median={ages.median():.2f}, max={ages.max():.2f})")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "submission.csv"
    verify(target)
