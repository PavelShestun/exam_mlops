import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from titanic_mlops.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET
from titanic_mlops.pipeline import build_pipeline


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Pclass": [1, 3, 2, 3, 1, 3],
            "Age": [38.0, None, 26.0, 35.0, 54.0, 19.0],
            "SibSp": [1, 0, 0, 1, 0, 0],
            "Parch": [0, 0, 1, 0, 0, 1],
            "Fare": [71.28, 7.92, None, 8.05, 51.86, 13.0],
            "Sex": ["female", "male", "female", "male", "male", "female"],
            "Embarked": ["C", "S", None, "S", "Q", "S"],
            "Survived": [1, 0, 1, 0, 0, 1],
        }
    )


@pytest.fixture
def unseen_passengers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Pclass": [2, 3, 1],
            "Age": [np.nan, 31.0, 44.0],
            "SibSp": [0, 1, 0],
            "Parch": [0, 1, 0],
            "Fare": [15.0, np.nan, 50.0],
            "Sex": ["other", "female", "male"],
            "Embarked": ["Z", np.nan, "C"],
        }
    )


@pytest.fixture
def fitted_pipeline() -> Pipeline:
    sample = _make_sample_df()
    pipeline = build_pipeline()
    pipeline.fit(sample[FEATURES], sample[TARGET])
    return pipeline


def test_build_pipeline_sets_classifier_params() -> None:
    pipeline = build_pipeline(alpha=2.5, max_iter=500)

    assert isinstance(pipeline, Pipeline)
    classifier = pipeline.named_steps["classifier"]
    assert isinstance(classifier, LogisticRegression)
    assert classifier.alpha == 2.5
    assert classifier.max_iter == 500


def test_build_pipeline_configures_preprocessing() -> None:
    pipeline = build_pipeline()

    assert list(pipeline.named_steps) == ["preprocessor", "classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]
    assert isinstance(preprocessor, ColumnTransformer)
    transformers = {
        name: (transformer, columns)
        for name, transformer, columns in preprocessor.transformers
    }
    numeric, numeric_columns = transformers["num"]
    categorical, categorical_columns = transformers["cat"]
    assert numeric_columns == NUMERIC_FEATURES
    assert categorical_columns == CATEGORICAL_FEATURES
    (_, numeric_imputer), (_, scaler) = numeric.steps
    (_, categorical_imputer), (_, encoder) = categorical.steps
    assert isinstance(numeric_imputer, SimpleImputer)
    assert numeric_imputer.strategy == "median"
    assert isinstance(scaler, StandardScaler)
    assert isinstance(categorical_imputer, SimpleImputer)
    assert categorical_imputer.strategy == "most_frequent"
    assert isinstance(encoder, OneHotEncoder)
    assert encoder.handle_unknown == "ignore"


def test_pipeline_predicts_binary_labels_with_missing_and_unseen_values(
    fitted_pipeline: Pipeline, unseen_passengers: pd.DataFrame
) -> None:
    predictions = fitted_pipeline.predict(unseen_passengers)

    assert predictions.shape == (len(unseen_passengers),)
    assert set(predictions).issubset({0, 1})


def test_pipeline_predict_proba_returns_valid_binary_probabilities(
    fitted_pipeline: Pipeline, unseen_passengers: pd.DataFrame
) -> None:
    probabilities = fitted_pipeline.predict_proba(unseen_passengers)

    assert probabilities.shape == (len(unseen_passengers), 2)
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


@pytest.mark.filterwarnings("error::FutureWarning")
def test_pipeline_fits_without_deprecation_warnings() -> None:
    sample = _make_sample_df()
    pipeline = build_pipeline(alpha=2.5, max_iter=500)

    pipeline.fit(sample[FEATURES], sample[TARGET])
