from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from titanic_mlops.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_pipeline(
    alpha: float = 1.0,
    max_iter: int = 1000,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> Pipeline:
    """Build the preprocessing and logistic regression pipeline for Titanic data."""
    num_cols = NUMERIC_FEATURES if numeric_features is None else numeric_features
    cat_cols = (
        CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    )

    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(alpha=alpha, max_iter=max_iter)),
        ]
    )
