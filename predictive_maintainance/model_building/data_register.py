import sys
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "predictive_maintainance" / "data" / "engine_data.csv"

EXPECTED_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition",
]
TARGET = "Engine Condition"

def validate_and_summarize(path: Path):
    if not path.exists():
        sys.exit(f"[FAIL] Dataset not found: {path}")

    df = pd.read_csv(path)
    print(f"[OK] Loaded dataset: {path.name} (Rows: {df.shape[0]:,}, Cols: {df.shape[1]})")

    # 1. Validate Columns
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"[FAIL] Missing expected columns: {missing}")
    print("[OK] All expected columns are present.")

    # 2. Validate Data Types & Target Value Constraints
    features = [c for c in EXPECTED_COLUMNS if c != TARGET]
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        sys.exit(f"[FAIL] Non-numeric sensor columns: {non_numeric}")

    target_values = set(df[TARGET].dropna().unique())
    if not target_values.issubset({0, 1}):
        sys.exit(f"[FAIL] {TARGET} must only contain binary values (0/1), found: {target_values}")

    print("[OK] Data validation passed successfully!")

    # 3. Quick Summary
    print("\n" + "="*40 + "\nDATASET SUMMARY\n" + "="*40)
    print(f"Duplicates: {df.duplicated().sum()}")
    print(f"Nulls: {df.isnull().sum().sum()}")
    print("\nTarget Distribution:")
    print(df[TARGET].value_counts(normalize=True).round(4) * 100)
    print("="*40)

def main():
    parser = argparse.ArgumentParser(description="Register and validate engine dataset.")
    parser.add_argument("--file", type=Path, default=DATA_PATH, help="Path to the CSV file")
    args = parser.parse_args()

    validate_and_summarize(args.file)
    print("[SUCCESS] Dataset registered and validated.")

if __name__ == "__main__":
    main()
