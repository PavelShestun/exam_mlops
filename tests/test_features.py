import pandas as pd
import pytest

from titanic_mlops.features import add_titanic_features, extract_title


def _make_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": [
                "Braund, Mr. Owen Harris",
                "Cumings, Mrs. John Bradley",
                "Heikkinen, Miss. Laina",
                "Palsson, Master. Gosta Leonard",
                "Aubart, Mme. Leontine Pauline",
                "Sagesser, Mlle. Emma",
                "Unknown name without title",
            ],
            "SibSp": [1, 1, 0, 3, 0, 0, 0],
            "Parch": [0, 0, 0, 1, 0, 0, 0],
            "Cabin": [None, "C85", None, None, "B35", " e46", None],
        }
    )


def test_extract_title_normalizes_and_groups_rare() -> None:
    names = pd.Series(
        [
            "Braund, Mr. Owen",
            "Cumings, Mrs. John",
            "Heikkinen, Miss. Laina",
            "Palsson, Master. Gosta",
            "Sagesser, Mlle. Emma",
            "Reynaldo, Ms. Encarnacion",
            "Aubart, Mme. Leontine",
            "Minahan, Dr. William",
            "No comma here",
            None,
        ]
    )

    titles = extract_title(names)

    assert list(titles) == [
        "Mr",
        "Mrs",
        "Miss",
        "Master",
        "Miss",
        "Miss",
        "Mrs",
        "Rare",
        "Rare",
        "Rare",
    ]


def test_add_titanic_features_creates_expected_columns() -> None:
    df = _make_raw_df()

    result = add_titanic_features(df)

    assert list(result["Title"]) == [
        "Mr",
        "Mrs",
        "Miss",
        "Master",
        "Mrs",
        "Miss",
        "Rare",
    ]
    assert list(result["FamilySize"]) == [2, 2, 1, 5, 1, 1, 1]
    assert list(result["IsAlone"]) == [0, 0, 1, 0, 1, 1, 1]
    assert list(result["HasCabin"]) == [0, 1, 0, 0, 1, 1, 0]
    assert list(result["Deck"]) == [
        "Unknown",
        "C",
        "Unknown",
        "Unknown",
        "B",
        "E",
        "Unknown",
    ]


def test_add_titanic_features_does_not_mutate_input() -> None:
    df = _make_raw_df()
    original_columns = list(df.columns)

    result = add_titanic_features(df)

    assert list(df.columns) == original_columns
    assert "FamilySize" not in df.columns
    assert "FamilySize" in result.columns


def test_add_titanic_features_raises_on_missing_columns() -> None:
    df = pd.DataFrame({"Name": ["Braund, Mr. Owen"]})

    with pytest.raises(ValueError, match="Cabin"):
        add_titanic_features(df)
