from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure",
    "Coolant pressure", "lub oil temp", "Coolant temp",
    "Engine Condition"
]

def validate(path: str = "data/engine_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    extra = sorted(set(df.columns) - set(EXPECTED_COLUMNS))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df[EXPECTED_COLUMNS].isna().any().any():
        raise ValueError("Required columns contain missing values.")
    if not set(df["Engine Condition"].unique()).issubset({0, 1}):
        raise ValueError("Engine Condition must contain binary labels 0 and 1.")
    print(f"Shape: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Target counts:\\n{df['Engine Condition'].value_counts().sort_index()}")
    if extra:
        print(f"Additional columns (not used): {extra}")
    return df

if __name__ == "__main__":
    validate()
