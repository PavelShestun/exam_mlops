"""Run with the project installed and data mounted under TITANIC_PROJECT_DIR."""

import os
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator  # ty: ignore[import-not-found]
from airflow.sdk import DAG  # ty: ignore[import-not-found]

PROJECT_DIR = os.getenv("TITANIC_PROJECT_DIR", str(Path(__file__).resolve().parents[1]))

with DAG(
    dag_id="titanic_pipeline",
    schedule=None,
    catchup=False,
    max_active_runs=1,
) as dag:
    prepare = BashOperator(
        task_id="prepare",
        cwd=PROJECT_DIR,
        bash_command="python -m titanic_mlops.prepare",
    )
    train = BashOperator(
        task_id="train",
        cwd=PROJECT_DIR,
        bash_command="""\
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://mlflow:5000}"
python - <<'PY'
from pathlib import Path

from titanic_mlops.train import train_and_log

print(train_and_log(data_path=Path("data/processed/train_features.csv")))
PY""",
    )

    prepare >> train
