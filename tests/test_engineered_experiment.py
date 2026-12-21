from pathlib import Path

import mlflow.sklearn
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from titanic_mlops.data import (
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    load_train_data,
)
from titanic_mlops.pipeline import build_pipeline
from titanic_mlops.train import EXPERIMENT_NAME, train_and_log


def _make_engineered_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Pclass": [1, 3, 2, 3, 1, 2, 1, 3, 2, 3] * 2,
            "Age": [38.0, None, 26.0, 35.0, 54.0, 29.0, 19.0, 42.0, None, 24.0] * 2,
            "SibSp": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2,
            "Parch": [0, 0, 0, 0, 0, 1, 0, 0, 1, 0] * 2,
            "Fare": [71.28, 7.92, None, 8.05, 51.86, 13.0, 30.0, 9.5, 26.0, 7.25] * 2,
            "Sex": ["female", "male", "female", "male", "male"] * 4,
            "Embarked": ["C", "S", None, "S", "Q"] * 4,
            "Title": ["Mrs", "Mr", "Miss", "Mr", "Rare"] * 4,
            "FamilySize": [2, 1, 1, 2, 1, 2, 1, 2, 2, 1] * 2,
            "IsAlone": [0, 1, 1, 0, 1, 0, 1, 0, 0, 1] * 2,
            "HasCabin": [1, 0, 0, 0, 1, 1, 1, 0, 0, 0] * 2,
            "Deck": ["C", "Unknown", "Unknown", "Unknown", "B"] * 4,
            "Survived": [1, 0, 1, 0, 0, 1, 1, 0, 1, 0] * 2,
        }
    )


def test_load_train_data_supports_engineered_features(tmp_path: Path) -> None:
    csv_path = tmp_path / "train_features.csv"
    _make_engineered_df().to_csv(csv_path, index=False)

    x_data, y_data = load_train_data(csv_path, features=ENGINEERED_FEATURES)

    assert list(x_data.columns) == ENGINEERED_FEATURES
    assert len(x_data) == len(y_data) == 20


def test_build_pipeline_supports_engineered_columns() -> None:
    df = _make_engineered_df()
    pipeline = build_pipeline(
        numeric_features=ENGINEERED_NUMERIC_FEATURES,
        categorical_features=ENGINEERED_CATEGORICAL_FEATURES,
    )
    pipeline.fit(df[ENGINEERED_FEATURES], df["Survived"])

    preds = pipeline.predict(df[ENGINEERED_FEATURES].head(3))
    assert preds.shape == (3,)
    assert set(preds).issubset({0, 1})


def test_train_and_log_rejects_unknown_feature_set() -> None:
    with pytest.raises(ValueError, match="Unsupported feature_set"):
        train_and_log(feature_set="unknown")


@pytest.mark.integration
def test_train_and_log_engineered_records_mlflow_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "train_features.csv"
    _make_engineered_df().to_csv(csv_path, index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    metrics = train_and_log(
        data_path=csv_path,
        alpha=1.0,
        feature_set="engineered",
    )

    assert set(metrics.keys()) == {"accuracy", "f1", "roc_auc"}

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None

    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.params["feature_set"] == "engineered"
    assert runs[0].data.params["n_features"] == "12"

    logged_models = client.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{runs[0].info.run_id}'",
    )
    assert len(logged_models) == 1
    loaded_model = mlflow.sklearn.load_model(f"models:/{logged_models[0].model_id}")
    preds = loaded_model.predict(_make_engineered_df()[ENGINEERED_FEATURES].head(2))
    assert preds.shape == (2,)
