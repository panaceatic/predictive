from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.validate_data import validate

FEATURES = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure",
    "Coolant pressure", "lub oil temp", "Coolant temp"
]
TARGET = "Engine Condition"

def main():
    df = validate()
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    out = Path("artifacts/data")
    out.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(out / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(out / "test.csv", index=False)
    print(f"Saved train={len(X_train)} and test={len(X_test)} rows.")

if __name__ == "__main__":
    main()
