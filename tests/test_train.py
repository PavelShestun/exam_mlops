from pathlib import Path

import mlflow.sklearn
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from titanic_mlops.train import EXPERIMENT_NAME, train_and_log


def _make_sample_csv(path: Path) -> Path:
    df = pd.DataFrame(
        {
            "Pclass": [1, 3, 2, 3, 1, 2, 1, 3, 2, 3] * 2,
            "Age": [38.0, None, 26.0, 35.0, 54.0, 29.0, 19.0, 42.0, None, 24.0] * 2,
            "SibSp": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2,
            "Parch": [0, 0, 0, 0, 0, 1, 0, 0, 1, 0] * 2,
            "Fare": [71.28, 7.92, None, 8.05, 51.86, 13.0, 30.0, 9.5, 26.0, 7.25] * 2,
            "Sex": ["female", "male", "female", "male", "male"] * 4,
            "Embarked": ["C", "S", None, "S", "Q"] * 4,
            "Survived": [1, 0, 1, 0, 0, 1, 1, 0, 1, 0] * 2,
        }
    )
    df.to_csv(path, index=False)
    return path


@pytest.mark.integration
def test_train_and_log_records_metrics_params_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _make_sample_csv(tmp_path / "train.csv")
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    metrics = train_and_log(
        data_path=csv_path,
        test_size=0.2,
        random_state=42,
        alpha=1.5,
        max_iter=500,
    )

    assert set(metrics.keys()) == {"accuracy", "f1", "roc_auc"}
    for value in metrics.values():
        assert isinstance(value, float)
        assert 0.0 <= value <= 1.0

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None

    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]

    assert run.data.params["model_type"] == "LogisticRegression"
    assert run.data.params["alpha"] == "1.5"
    assert run.data.params["max_iter"] == "500"
    assert set(run.data.metrics.keys()) >= {"accuracy", "f1", "roc_auc"}

    logged_models = client.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
    )
    assert len(logged_models) == 1
    assert logged_models[0].name == "titanic-model"

    loaded_model = mlflow.sklearn.load_model(f"models:/{logged_models[0].model_id}")
    sample_x = pd.read_csv(csv_path).drop(columns=["Survived"]).head(3)
    preds = loaded_model.predict(sample_x)
    assert preds.shape == (3,)
    assert set(preds).issubset({0, 1})


def test_train_and_log_raises_on_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    with pytest.raises(FileNotFoundError):
        train_and_log(data_path=tmp_path / "missing.csv")
