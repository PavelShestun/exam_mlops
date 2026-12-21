"""Run from the repository root with uv run python -m titanic_mlops.random_forest."""

import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from titanic_mlops.data import load_train_data
from titanic_mlops.pipeline import build_pipeline
from titanic_mlops.train import DEFAULT_TRACKING_URI, EXPERIMENT_NAME

PARAMS_PATH = Path("experiments/random_forest/params.yaml")


def run_experiment(
    data_path: Path = Path("data/raw/train.csv"),
    params_path: Path = PARAMS_PATH,
) -> dict[str, float]:
    """Tune the entire pipeline on training folds and evaluate the winner once."""
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    seed = params["random_state"]
    x_data, y_data = load_train_data(data_path)
    x_train, x_val, y_train, y_val = train_test_split(
        x_data,
        y_data,
        test_size=params["test_size"],
        random_state=seed,
        stratify=y_data,
    )
    pipeline = build_pipeline()
    pipeline.set_params(classifier=RandomForestClassifier(random_state=seed))
    grid = {
        f"classifier__{key}": values for key, values in params["param_grid"].items()
    }
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="roc_auc",
        cv=StratifiedKFold(params["cv_folds"], shuffle=True, random_state=seed),
        error_score="raise",
    )

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="random-forest"):
        mlflow.log_artifact(str(params_path))
        mlflow.log_params(
            {
                "model_type": "RandomForestClassifier",
                "random_state": seed,
                "test_size": params["test_size"],
                "cv_folds": params["cv_folds"],
                "n_train": len(x_train),
                "n_val": len(x_val),
            }
        )
        search.fit(x_train, y_train)
        mlflow.log_params(
            {
                key.removeprefix("classifier__"): value
                for key, value in search.best_params_.items()
            }
        )
        results = search.cv_results_
        mlflow.log_table(
            {
                **{key: list(results[f"param_{key}"]) for key in grid},
                "mean_roc_auc": results["mean_test_score"].tolist(),
                "std_roc_auc": results["std_test_score"].tolist(),
            },
            artifact_file="cv_results.json",
        )
        model = search.best_estimator_
        predictions = model.predict(x_val)
        probabilities = model.predict_proba(x_val)[:, 1]
        metrics = {
            "cv_roc_auc": float(search.best_score_),
            "accuracy": float(accuracy_score(y_val, predictions)),
            "f1": float(f1_score(y_val, predictions)),
            "roc_auc": float(roc_auc_score(y_val, probabilities)),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="titanic-random-forest",
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )
    return metrics


if __name__ == "__main__":
    for metric, value in run_experiment().items():
        print(f"{metric}: {value:.4f}")
