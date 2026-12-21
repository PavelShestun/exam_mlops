from pathlib import Path

import pandas as pd

NUMERIC_FEATURES: list[str] = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES: list[str] = ["Sex", "Embarked"]
FEATURES: list[str] = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    *NUMERIC_FEATURES,
    "FamilySize",
    "IsAlone",
    "HasCabin",
]
ENGINEERED_CATEGORICAL_FEATURES: list[str] = [
    *CATEGORICAL_FEATURES,
    "Title",
    "Deck",
]
ENGINEERED_FEATURES: list[str] = [
    *ENGINEERED_NUMERIC_FEATURES,
    *ENGINEERED_CATEGORICAL_FEATURES,
]

TARGET: str = "Survived"


def load_train_data(
    path: Path,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Read a Titanic CSV and return its training features and integer labels."""
    selected_features = FEATURES if features is None else features
    data = pd.read_csv(path)
    missing_columns = {*selected_features, TARGET}.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    return data[selected_features].copy(), data[TARGET].astype(int)
