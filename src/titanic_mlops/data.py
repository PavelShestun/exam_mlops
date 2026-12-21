from pathlib import Path

import pandas as pd

NUMERIC_FEATURES: list[str] = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES: list[str] = ["Sex", "Embarked"]
FEATURES: list[str] = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
TARGET: str = "Survived"


def load_train_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read a Titanic CSV and return its training features and integer labels."""
    data = pd.read_csv(path)
    missing_columns = {*FEATURES, TARGET}.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    return data[FEATURES].copy(), data[TARGET].astype(int)
