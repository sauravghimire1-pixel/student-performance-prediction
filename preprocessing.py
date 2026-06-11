import pandas as pd
import numpy as np


def drop_duplicates_and_nulls(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Drop duplicate rows and columns with more than `threshold` missing values."""
    df = df.drop_duplicates()
    null_frac = df.isnull().mean()
    df = df.loc[:, null_frac < threshold]
    return df


def fill_missing(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """Fill missing numeric values using mean or median."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if strategy == "median":
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mean())
    return df


def create_pass_fail(df: pd.DataFrame, grade_col: str, threshold: int = 50) -> pd.DataFrame:
    """Create a binary pass/fail label from a numeric grade column."""
    df["pass_fail"] = (df[grade_col] >= threshold).astype(int)
    return df


def create_grade_band(df: pd.DataFrame, grade_col: str) -> pd.DataFrame:
    """Bin numeric grades into letter-grade bands: A, B, C, D, F."""
    bins = [0, 40, 50, 60, 70, 101]
    labels = ["F", "D", "C", "B", "A"]
    df["grade_band"] = pd.cut(df[grade_col], bins=bins, labels=labels, right=False)
    return df
