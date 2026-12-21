import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from titanic_mlops.data import load_train_data
from titanic_mlops.pipeline import build_pipeline

DEFAULT_DATA_PATH = Path("data/raw/train.csv")
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "titanic-baseline"


def train_and_log(
    data_path: Path = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    alpha: float = 1.0,
    max_iter: int = 1000,
) -> dict[str, float]:
    """Train baseline model and log params, metrics, and model to MLflow."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    x_data, y_data = load_train_data(data_path)
    x_train, x_val, y_train, y_val = train_test_split(
        x_data,
        y_data,
        test_size=test_size,
        random_state=random_state,
        stratify=y_data,
    )

    pipeline = build_pipeline(alpha=alpha, max_iter=max_iter)

    with mlflow.start_run(run_name="logreg-baseline"):
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_val)
        y_proba = pipeline.predict_proba(x_val)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_val, y_pred)),
            "f1": float(f1_score(y_val, y_pred)),
            "roc_auc": float(roc_auc_score(y_val, y_proba)),
        }

        mlflow.log_params(
            {
                "model_type": "LogisticRegression",
                "alpha": alpha,
                "max_iter": max_iter,
                "test_size": test_size,
                "random_state": random_state,
                "n_train": len(x_train),
                "n_val": len(x_val),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            pipeline,
            name="titanic-model",
            skops_trusted_types=["numpy.dtype"],
        )

    return metrics


def main() -> None:
    metrics = train_and_log()
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
