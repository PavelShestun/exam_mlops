from pathlib import Path

import pandas as pd

from titanic_mlops.prepare import prepare_datasets


def _make_sample_df(include_target: bool) -> pd.DataFrame:
    data: dict[str, list[object]] = {
        "Name": ["Braund, Mr. Owen", "Cumings, Mrs. John"],
        "SibSp": [1, 0],
        "Parch": [0, 0],
        "Cabin": [None, "C85"],
    }
    if include_target:
        data["Survived"] = [0, 1]
    return pd.DataFrame(data)


def test_prepare_datasets_writes_enriched_csvs(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    _make_sample_df(include_target=True).to_csv(raw_dir / "train.csv", index=False)
    _make_sample_df(include_target=False).to_csv(raw_dir / "test.csv", index=False)

    train_out, test_out = prepare_datasets(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )

    assert train_out.exists()
    assert test_out.exists()

    expected_cols = {"Title", "FamilySize", "IsAlone", "HasCabin", "Deck"}
    train_df = pd.read_csv(train_out)
    test_df = pd.read_csv(test_out)
    assert expected_cols.issubset(train_df.columns)
    assert expected_cols.issubset(test_df.columns)
    assert "Survived" in train_df.columns
    assert "Survived" not in test_df.columns
