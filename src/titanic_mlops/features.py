import pandas as pd

COMMON_TITLES: frozenset[str] = frozenset({"Mr", "Mrs", "Miss", "Master"})
TITLE_MAP: dict[str, str] = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
REQUIRED_COLUMNS: tuple[str, ...] = ("Name", "SibSp", "Parch", "Cabin")


def extract_title(names: pd.Series) -> pd.Series:
    """Extract and normalize passenger title from the Name column."""
    extracted = (
        names.fillna("")
        .astype(str)
        .str.extract(r",\s*([^.]+)\.", expand=False)
        .fillna("")
        .str.strip()
    )
    normalized = extracted.replace(TITLE_MAP)
    return normalized.where(normalized.isin(COMMON_TITLES), "Rare")


def add_titanic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df enriched with engineered Titanic features."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    result["Title"] = extract_title(result["Name"])

    family_size = result["SibSp"] + result["Parch"] + 1
    result["FamilySize"] = family_size
    result["IsAlone"] = (family_size == 1).astype(int)

    result["HasCabin"] = result["Cabin"].notna().astype(int)
    result["Deck"] = (
        result["Cabin"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str[:1]
        .str.upper()
        .replace("", "Unknown")
    )
    return result
