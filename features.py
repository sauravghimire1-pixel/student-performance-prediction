import pandas as pd


def encode_categoricals(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    return pd.get_dummies(df, columns=cols, drop_first=True)


def add_study_features(df: pd.DataFrame, study_hours_col: str) -> pd.DataFrame:
    """Derive study intensity categories from weekly study hours."""
    def categorize(h):
        if h < 5:
            return "low"
        elif h < 10:
            return "medium"
        else:
            return "high"
    df["study_intensity"] = df[study_hours_col].apply(categorize)
    return df


def add_parental_education_score(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Map parental education level to an ordinal score."""
    mapping = {
        "none": 0,
        "primary": 1,
        "secondary": 2,
        "higher": 3,
        "bachelor": 4,
        "master": 5,
    }
    df["parental_edu_score"] = df[col].str.lower().map(mapping).fillna(0)
    return df


def select_features(df: pd.DataFrame, drop_cols: list) -> pd.DataFrame:
    """Drop irrelevant or leakage columns before modelling."""
    return df.drop(columns=[c for c in drop_cols if c in df.columns])
