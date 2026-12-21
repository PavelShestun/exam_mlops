from pathlib import Path

import pandas as pd

from titanic_mlops.features import add_titanic_features

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_DIR = Path("data/processed")
FILES_TO_PREPARE: tuple[tuple[str, str], ...] = (
    ("train.csv", "train_features.csv"),
    ("test.csv", "test_features.csv"),
)


def prepare_datasets(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[Path, Path]:
    """Enrich raw train/test CSVs with engineered features and save them."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for input_name, output_name in FILES_TO_PREPARE:
        df = pd.read_csv(raw_dir / input_name)
        enriched = add_titanic_features(df)
        out_path = processed_dir / output_name
        enriched.to_csv(out_path, index=False)
        outputs.append(out_path)

    return outputs[0], outputs[1]


def main() -> None:
    train_out, test_out = prepare_datasets()
    print(f"Saved: {train_out}")
    print(f"Saved: {test_out}")


if __name__ == "__main__":
    main()
