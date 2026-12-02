"""Data preprocessing for Lok Sabha election outcome prediction."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from src.utils import save_json


LOGGER = logging.getLogger(__name__)

TARGET_COLUMN = "winner"
CATEGORICAL_FEATURES = ["state", "constituency", "party"]
NUMERIC_FEATURES = [
    "votes",
    "total_voters",
    "vote_percentage",
    "turnout_percentage",
    "year",
]
OPTIONAL_UNUSED_COLUMNS = [
    "candidate_age",
    "education",
    "assets",
    "liabilities",
    "criminal_cases",
    "candidate_percentage",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


COLUMN_ALIASES: Dict[str, List[str]] = {
    "year": ["year", "election_year", "poll_year", "ls_year", "source_year"],
    "state": ["state", "state_name", "st_name", "state_ut", "state_or_ut", "state/ut"],
    "constituency": [
        "constituency",
        "constituency_name",
        "pc_name",
        "pc",
        "parliamentary_constituency",
        "seat",
        "ac_name",
    ],
    "candidate": ["candidate", "candidate_name", "name", "cand_name"],
    "party": ["party", "party_name", "party_abbreviation", "party_abbr", "symbol"],
    "votes": ["votes", "total_votes", "candidate_votes", "evm_votes", "valid_votes", "total"],
    "vote_percentage": [
        "vote_percentage",
        "vote_percent",
        "vote_share",
        "votes_percent",
        "percentage_votes",
        "percent_votes",
        "vote%",
        "vote_%",
        "candidate_percentage",
        "candidate percent",
    ],
    "turnout_percentage": [
        "turnout_percentage",
        "total_vote_percentage",
        "total_vote_percent",
        "turnout",
        "voter_turnout",
        "turnout_percent",
    ],
    "total_vote": ["total_vote", "total_votes", "votes_cast", "votes_polled", "valid_vote_count"],
    "candidate_age": ["candidate_age", "age", "cand_age"],
    "gender": ["gender", "sex"],
    "education": ["education", "education_level", "educational_qualification", "qualification"],
    "assets": ["assets", "asset", "total_assets", "declared_assets", "movable_assets"],
    "liabilities": ["liabilities", "liability", "total_liabilities", "declared_liabilities"],
    "criminal_cases": [
        "criminal_cases",
        "criminal_case",
        "criminal",
        "cases",
        "total_criminal_cases",
        "pending_criminal_cases",
    ],
    "total_voters": ["total_voters", "electors", "total_electors", "voters", "total_votes_polled"],
    "winner": ["winner", "won", "is_winner", "declared_winner", "win"],
    "rank": ["rank", "position", "candidate_position"],
    "result": ["result", "status", "outcome"],
}


def clean_column_name(name: object) -> str:
    """Normalize a raw column name into snake_case."""

    cleaned = str(name).strip().lower()
    cleaned = cleaned.replace("%", " percent ")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return cleaned.strip("_")


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map different dataset column names into the project's canonical schema."""

    frame = df.copy()
    frame.columns = [clean_column_name(column) for column in frame.columns]

    # Merge aliases into canonical columns, preserving the first non-null value.
    for canonical, aliases in COLUMN_ALIASES.items():
        alias_names = {clean_column_name(alias) for alias in aliases}
        matching_columns = [column for column in frame.columns if column in alias_names]
        for column in matching_columns:
            if column == canonical:
                continue
            if canonical not in frame.columns:
                frame[canonical] = frame[column]
            else:
                frame[canonical] = frame[canonical].combine_first(frame[column])
            frame = frame.drop(columns=[column])

    frame = frame.loc[:, ~frame.columns.duplicated()]
    return frame


def parse_numeric_value(value: object, is_money: bool = False, is_percent: bool = False) -> float:
    """Convert messy vote, percentage, age, money, and case-count fields to floats."""

    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if is_percent and 0 < number <= 1:
            return number * 100
        return number

    text = str(value).strip().lower()
    if text in {"", "-", "--", "na", "n/a", "nan", "none", "not available"}:
        return np.nan

    negative = text.startswith("-") or (text.startswith("(") and text.endswith(")"))
    text_no_commas = text.replace(",", "")
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text_no_commas)
    if not numbers:
        return np.nan

    number = float(numbers[0])
    if is_money and abs(number) < 10000:
        multiplier = 1.0
        if re.search(r"\b(crore|crores|cr)\b", text):
            multiplier = 10_000_000.0
        elif re.search(r"\b(lakh|lakhs|lac|lacs)\b", text):
            multiplier = 100_000.0
        elif re.search(r"\b(thousand|k)\b", text):
            multiplier = 1_000.0
        number *= multiplier

    if is_percent and 0 < number <= 1 and "%" not in text:
        number *= 100
    return -abs(number) if negative else number


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all numeric model inputs to reliable numeric dtype."""

    frame = df.copy()
    money_columns = {"assets", "liabilities"}
    percent_columns = {"vote_percentage", "turnout_percentage"}
    numeric_candidates = set(NUMERIC_FEATURES + ["votes", "year", "rank", "total_vote", "total_vote_percentage"])

    for column in numeric_candidates.intersection(frame.columns):
        frame[column] = frame[column].apply(
            parse_numeric_value,
            is_money=column in money_columns,
            is_percent=column in percent_columns,
        )

    return frame


def normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim categorical columns and replace empty strings with missing values."""

    frame = df.copy()
    text_columns = [column for column in frame.columns if frame[column].dtype == "object"]
    for column in text_columns:
        frame[column] = frame[column].astype(str).str.strip()
        frame[column] = frame[column].replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return frame


def coerce_winner_series(series: pd.Series) -> pd.Series:
    """Convert existing winner/result labels into 0/1 values."""

    positive = {"1", "true", "yes", "y", "won", "win", "winner", "elected", "declared"}
    negative = {"0", "false", "no", "n", "lost", "loss", "defeated"}

    def convert(value: object) -> float:
        if pd.isna(value):
            return np.nan
        text = str(value).strip().lower()
        if text in positive:
            return 1.0
        if text in negative:
            return 0.0
        numeric = parse_numeric_value(value)
        if not np.isnan(numeric):
            return 1.0 if numeric == 1 else 0.0
        return np.nan

    return series.apply(convert)


def create_winner_column(df: pd.DataFrame) -> pd.DataFrame:
    """Create Winner = 1 for the highest vote-getter in each constituency/year."""

    frame = df.copy()

    if TARGET_COLUMN in frame.columns:
        frame[TARGET_COLUMN] = coerce_winner_series(frame[TARGET_COLUMN])
        if frame[TARGET_COLUMN].notna().any():
            frame[TARGET_COLUMN] = frame[TARGET_COLUMN].fillna(0).astype(int)
            return frame

    if "result" in frame.columns:
        converted = coerce_winner_series(frame["result"])
        if converted.notna().any():
            frame[TARGET_COLUMN] = converted.fillna(0).astype(int)
            return frame

    if "rank" in frame.columns and frame["rank"].notna().any():
        frame[TARGET_COLUMN] = (frame["rank"] == 1).astype(int)
        return frame

    if "votes" not in frame.columns:
        raise ValueError("Cannot create Winner column because no votes/rank/result column was found.")

    group_keys = [column for column in ["year", "constituency"] if column in frame.columns]
    if not group_keys:
        raise ValueError("Cannot create Winner column because no constituency/year grouping columns were found.")

    max_votes = frame.groupby(group_keys, dropna=False)["votes"].transform("max")
    frame[TARGET_COLUMN] = ((frame["votes"] == max_votes) & frame["votes"].notna()).astype(int)
    return frame


def create_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create useful derived fields when source columns are missing."""

    frame = df.copy()
    if {"votes", "total_voters"}.issubset(frame.columns):
        denominator = frame["total_voters"].replace({0: np.nan})
        calculated_vote_share = (frame["votes"] / denominator) * 100
        if "vote_percentage" not in frame.columns:
            frame["vote_percentage"] = calculated_vote_share
        else:
            frame["vote_percentage"] = frame["vote_percentage"].fillna(calculated_vote_share)

    if "total_vote" in frame.columns and "total_voters" in frame.columns:
        total_vote_numeric = frame["total_vote"].apply(parse_numeric_value)
        denominator = frame["total_voters"].apply(parse_numeric_value).replace({0: np.nan})
        calculated_turnout = (total_vote_numeric / denominator) * 100
        if "turnout_percentage" not in frame.columns:
            frame["turnout_percentage"] = calculated_turnout
        else:
            frame["turnout_percentage"] = frame["turnout_percentage"].fillna(calculated_turnout)

    if "turnout_percentage" in frame.columns and frame["turnout_percentage"].dropna().max() <= 1:
        frame["turnout_percentage"] = frame["turnout_percentage"] * 100

    if "vote_percentage" in frame.columns and frame["vote_percentage"].dropna().max() <= 1:
        frame["vote_percentage"] = frame["vote_percentage"] * 100

    return frame


def ensure_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all Streamlit input features exist for training and inference."""

    frame = df.copy()
    if "state" not in frame.columns:
        frame["state"] = "Maharashtra"

    for column in CATEGORICAL_FEATURES:
        if column not in frame.columns:
            frame[column] = "Unknown"
        frame[column] = frame[column].fillna("Unknown").astype(str)

    for column in NUMERIC_FEATURES:
        if column not in frame.columns:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        median_value = frame[column].median()
        frame[column] = frame[column].fillna(0.0 if np.isnan(median_value) else median_value)

    if "state" in frame.columns:
        frame["state"] = frame["state"].replace({"Unknown": "Maharashtra", "unknown": "Maharashtra"})

    return frame


def preprocess_election_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline and return a clean DataFrame."""

    LOGGER.info("Starting preprocessing for %s rows and %s columns", *raw_df.shape)
    frame = canonicalize_columns(raw_df)
    frame = normalize_text_columns(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    frame = convert_numeric_columns(frame)
    frame = create_derived_columns(frame)
    frame = ensure_model_features(frame)
    frame = create_winner_column(frame)
    frame = frame.drop(columns=[column for column in OPTIONAL_UNUSED_COLUMNS if column in frame.columns])
    frame = frame.drop_duplicates().reset_index(drop=True)
    LOGGER.info("Finished preprocessing: %s rows and %s columns", *frame.shape)
    return frame


def get_model_frame(processed_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return X and y for model training."""

    missing = [column for column in MODEL_FEATURES + [TARGET_COLUMN] if column not in processed_df.columns]
    if missing:
        raise KeyError(f"Processed data is missing required columns: {missing}")

    model_frame = processed_df[MODEL_FEATURES + [TARGET_COLUMN]].dropna(subset=[TARGET_COLUMN]).copy()
    model_frame[TARGET_COLUMN] = model_frame[TARGET_COLUMN].astype(int)
    return model_frame[MODEL_FEATURES], model_frame[TARGET_COLUMN]


def generate_eda_summary(df: pd.DataFrame) -> Dict[str, object]:
    """Create reusable dataset statistics for CLI output and Streamlit."""

    numeric_columns = [column for column in df.select_dtypes(include=[np.number]).columns]
    categorical_columns = [column for column in CATEGORICAL_FEATURES if column in df.columns]

    summary: Dict[str, object] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "duplicates": int(df.duplicated().sum()),
        "missing_values": {column: int(count) for column, count in df.isna().sum().items()},
        "target_distribution": {
            str(label): int(count) for label, count in df[TARGET_COLUMN].value_counts().sort_index().items()
        }
        if TARGET_COLUMN in df.columns
        else {},
        "numeric_statistics": df[numeric_columns].describe().round(3).to_dict() if numeric_columns else {},
        "categorical_top_values": {
            column: df[column].value_counts().head(10).to_dict() for column in categorical_columns
        },
    }
    return summary


def build_feature_schema(df: pd.DataFrame) -> Dict[str, object]:
    """Capture feature metadata used by the Streamlit prediction form."""

    defaults: Dict[str, object] = {}
    category_options: Dict[str, List[str]] = {}

    for column in CATEGORICAL_FEATURES:
        values = sorted(value for value in df[column].dropna().astype(str).unique() if value)
        category_options[column] = values or ["Unknown"]
        defaults[column] = category_options[column][0]

    for column in NUMERIC_FEATURES:
        median = pd.to_numeric(df[column], errors="coerce").median()
        defaults[column] = float(0.0 if np.isnan(median) else median)

    return {
        "model_features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target_column": TARGET_COLUMN,
        "defaults": defaults,
        "category_options": category_options,
    }


def save_processed_outputs(processed_df: pd.DataFrame, processed_dir: Path) -> None:
    """Save cleaned data, EDA summary, and feature schema."""

    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(processed_dir / "processed_loksabha_elections.csv", index=False)
    save_json(generate_eda_summary(processed_df), processed_dir / "eda_summary.json")
    save_json(build_feature_schema(processed_df), processed_dir / "feature_schema.json")
