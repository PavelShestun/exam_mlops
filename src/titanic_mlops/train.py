import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from titanic_mlops.data import (
    CATEGORICAL_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    load_train_data,
)
from titanic_mlops.pipeline import build_pipeline

DEFAULT_DATA_PATH = Path("data/raw/train.csv")
DEFAULT_ENGINEERED_DATA_PATH = Path("data/processed/train_features.csv")
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "titanic-baseline"


def train_and_log(
    data_path: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    alpha: float = 1.0,
    max_iter: int = 1000,
    feature_set: str = "baseline",
) -> dict[str, float]:
    """Train model and log params, metrics, and model to MLflow."""
    if feature_set == "baseline":
        selected_features = FEATURES
        num_cols = NUMERIC_FEATURES
        cat_cols = CATEGORICAL_FEATURES
        resolved_path = DEFAULT_DATA_PATH if data_path is None else data_path
    elif feature_set == "engineered":
        selected_features = ENGINEERED_FEATURES
        num_cols = ENGINEERED_NUMERIC_FEATURES
        cat_cols = ENGINEERED_CATEGORICAL_FEATURES
        resolved_path = (
            DEFAULT_ENGINEERED_DATA_PATH if data_path is None else data_path
        )
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    x_data, y_data = load_train_data(resolved_path, features=selected_features)
    x_train, x_val, y_train, y_val = train_test_split(
        x_data,
        y_data,
        test_size=test_size,
        random_state=random_state,
        stratify=y_data,
    )

    pipeline = build_pipeline(
        alpha=alpha,
        max_iter=max_iter,
        numeric_features=num_cols,
        categorical_features=cat_cols,
    )

    run_name = f"logreg-{feature_set}"
    with mlflow.start_run(run_name=run_name):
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
                "feature_set": feature_set,
                "n_features": len(selected_features),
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
    parser = argparse.ArgumentParser(description="Train Titanic LogisticRegression.")
    parser.add_argument(
        "--feature-set",
        choices=["baseline", "engineered"],
        default="baseline",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--data-path", type=Path, default=None)
    args = parser.parse_args()

    metrics = train_and_log(
        data_path=args.data_path,
        alpha=args.alpha,
        feature_set=args.feature_set,
    )
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
