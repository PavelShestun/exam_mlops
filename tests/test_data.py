from pathlib import Path

import pandas as pd
import pytest

from titanic_mlops.data import FEATURES, TARGET, load_train_data


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Survived": [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            "Fare": [7.25, 71.28, 8.05, None, 26.0, 9.5],
            "Pclass": [3, 1, 3, 2, 1, 3],
            "Sex": ["male", "female", "male", "female", "male", "female"],
            "Age": [22.0, 38.0, None, 28.0, 54.0, 19.0],
            "SibSp": [1, 1, 0, 0, 0, 0],
            "Embarked": ["S", "C", None, "S", "Q", "S"],
            "Parch": [0, 0, 0, 1, 0, 0],
        }
    )


def test_load_train_data_returns_expected_features_and_target(tmp_path: Path) -> None:
    sample = _make_sample_df()
    path = tmp_path / "train.csv"
    sample.to_csv(path, index=False)

    x_data, y_data = load_train_data(path)

    expected_features = ["Pclass", "Age", "SibSp", "Parch", "Fare", "Sex", "Embarked"]
    assert expected_features == FEATURES
    assert TARGET == "Survived"
    pd.testing.assert_frame_equal(x_data, sample[expected_features])
    pd.testing.assert_series_equal(y_data, sample["Survived"].astype(int))


def test_load_train_data_ignores_extra_columns(tmp_path: Path) -> None:
    sample = _make_sample_df().assign(
        PassengerId=range(1, 7), Name="Passenger", Cabin="C85"
    )
    path = tmp_path / "train.csv"
    sample.to_csv(path, index=False)

    x_data, _ = load_train_data(path)

    assert x_data.columns.tolist() == FEATURES


@pytest.mark.parametrize("column", [*FEATURES, TARGET])
def test_load_train_data_raises_on_missing_column(tmp_path: Path, column: str) -> None:
    path = tmp_path / "train.csv"
    _make_sample_df().drop(columns=column).to_csv(path, index=False)

    with pytest.raises(ValueError, match=column):
        load_train_data(path)


def test_load_train_data_reports_all_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    _make_sample_df().drop(columns=["Age", "Survived"]).to_csv(path, index=False)

    with pytest.raises(ValueError) as error:
        load_train_data(path)

    assert "Age" in str(error.value)
    assert "Survived" in str(error.value)


def test_load_train_data_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_train_data(tmp_path / "nonexistent.csv")
