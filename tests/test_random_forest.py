import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier

from titanic_mlops.random_forest import run_experiment
from titanic_mlops.train import EXPERIMENT_NAME


@pytest.mark.integration
def test_forest_logs_search_and_reloadable_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    sample = pd.DataFrame(
        {
            "Pclass": [1, 3, 2, 1] * 5,
            "Age": [30, None, 18, 40] * 5,
            "SibSp": [0, 1, 0, 2] * 5,
            "Parch": [0, 0, 1, 0] * 5,
            "Fare": [30, 7, None, 50] * 5,
            "Sex": ["male", "female", "male", "female"] * 5,
            "Embarked": ["S", None, "C", "Q"] * 5,
            "Survived": [1, 0, 0, 1] * 5,
        }
    )
    csv_path = tmp_path / "train.csv"
    sample.to_csv(csv_path, index=False)
    params_path = tmp_path / "params.yaml"
    params_path.write_text(
        "random_state: 7\ntest_size: 0.3\ncv_folds: 2\n"
        "param_grid:\n  n_estimators: [2, 4]\n",
        encoding="utf-8",
    )

    metrics = run_experiment(csv_path, params_path)

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.params["n_val"] == "6"
    assert set(metrics) == {"accuracy", "f1", "roc_auc", "cv_roc_auc"}
    assert run.data.metrics == pytest.approx(metrics)
    table_path = client.download_artifacts(run.info.run_id, "cv_results.json")
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    assert len(table["data"]) == 2
    scores = [row[table["columns"].index("mean_roc_auc")] for row in table["data"]]
    assert max(scores) == pytest.approx(metrics["cv_roc_auc"])

    model = mlflow.sklearn.load_model(f"runs:/{run.info.run_id}/titanic-random-forest")
    classifier = model.named_steps["classifier"]
    assert isinstance(classifier, RandomForestClassifier)
    assert classifier.n_estimators == int(run.data.params["n_estimators"])
    assert classifier.random_state == 7
    assert model.predict(sample.drop(columns="Survived")).shape == (len(sample),)
