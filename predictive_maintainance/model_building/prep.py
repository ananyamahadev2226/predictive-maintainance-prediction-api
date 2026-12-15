from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "predictive_maintainance" / "data" / "engine_data.csv"

FEATURES = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]
TARGET = "Engine Condition"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {DATA_PATH.name}: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    n_start = len(df)

    # Keep only target and features we care about
    keep_cols = FEATURES + [TARGET]
    df = df[keep_cols]

    # Remove missing values and duplicates
    n_missing = df.isnull().any(axis=1).sum()
    df = df.dropna()
    n_dupes = df.duplicated().sum()
    df = df.drop_duplicates()

    # Enforce target dtypes
    df[TARGET] = df[TARGET].astype(int)
    df = df.reset_index(drop=True)

    print(f"Rows with missing values removed: {n_missing}")
    print(f"Duplicate rows removed: {n_dupes}")
    print(f"Rows kept: {len(df):,} of {n_start:,}")
    return df


def split_and_save(df: pd.DataFrame) -> None:
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    X_train.to_csv(ROOT / "Xtrain.csv", index=False)
    X_test.to_csv(ROOT / "Xtest.csv", index=False)
    y_train.to_csv(ROOT / "ytrain.csv", index=False)
    y_test.to_csv(ROOT / "ytest.csv", index=False)

    print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")
    print("Class share (%) in train:", (y_train.value_counts(normalize=True) * 100).round(2).to_dict())
    print("Class share (%) in test: ", (y_test.value_counts(normalize=True) * 100).round(2).to_dict())
    print(f"Saved Xtrain/Xtest/ytrain/ytest CSVs to: {ROOT}")


def main() -> None:
    df = load_data()
    df = clean_data(df)
    split_and_save(df)
    print("\n[SUCCESS] Data preparation complete.")


if __name__ == "__main__":
    main()
