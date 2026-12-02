"""Shared utilities for data access, paths, logging, and persistence."""

from __future__ import annotations

import json
import logging
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "akashpatil1008/indian-loksabha-elections-result-2009-to-2019"
)
ZIP_FILE_NAME = "indian-loksabha-elections-result-2009-to-2019.zip"


@dataclass(frozen=True)
class ProjectPaths:
    """Centralized filesystem paths used across the project."""

    root: Path = PROJECT_ROOT
    data: Path = PROJECT_ROOT / "data"
    raw_data: Path = PROJECT_ROOT / "data" / "raw"
    processed_data: Path = PROJECT_ROOT / "data" / "processed"
    models: Path = PROJECT_ROOT / "models"
    app: Path = PROJECT_ROOT / "app"
    reports: Path = PROJECT_ROOT / "reports"
    figures: Path = PROJECT_ROOT / "reports" / "figures"


def get_project_paths() -> ProjectPaths:
    """Return project paths without requiring callers to know folder layout."""

    return ProjectPaths()


def ensure_directories(paths: Optional[ProjectPaths] = None) -> ProjectPaths:
    """Create project output directories used by the pipeline."""

    paths = paths or get_project_paths()
    for directory in [
        paths.data,
        paths.raw_data,
        paths.processed_data,
        paths.models,
        paths.reports,
        paths.figures,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a compact logger for scripts and notebooks."""

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("election_prediction")


def download_dataset(
    url: str = DEFAULT_DATASET_URL,
    raw_dir: Optional[Path] = None,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download the Kaggle dataset zip file automatically when missing.

    The project uses the same endpoint as the provided curl command, but keeps
    the download inside Python so a fresh clone can prepare data by running
    `python main.py`.
    """

    raw_dir = raw_dir or get_project_paths().raw_data
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / ZIP_FILE_NAME

    if zip_path.exists() and not force:
        logging.getLogger(__name__).info("Dataset zip already exists: %s", zip_path)
        return zip_path

    import requests

    logging.getLogger(__name__).info("Downloading dataset from %s", url)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with zip_path.open("wb") as file_handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file_handle.write(chunk)

    return zip_path


def extract_dataset(zip_path: Path, raw_dir: Optional[Path] = None, force: bool = False) -> List[Path]:
    """Extract the dataset zip and return the discovered CSV paths."""

    raw_dir = raw_dir or get_project_paths().raw_data
    existing_csvs = discover_csv_files(raw_dir)
    if existing_csvs and not force:
        logging.getLogger(__name__).info("CSV files already extracted in %s", raw_dir)
        return existing_csvs

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(raw_dir)

    return discover_csv_files(raw_dir)


def discover_csv_files(directory: Path) -> List[Path]:
    """Find all CSV files recursively in a directory."""

    return sorted(path for path in directory.rglob("*.csv") if path.is_file())


def infer_year_from_filename(path: Path) -> Optional[int]:
    """Infer an election year from file names such as results_2019.csv."""

    match = re.search(r"(20\d{2}|19\d{2})", path.name)
    return int(match.group(1)) if match else None


def read_csv_safely(path: Path) -> pd.DataFrame:
    """Read CSV files with common encodings seen in public datasets."""

    last_error: Optional[Exception] = None
    for encoding in ["utf-8", "utf-8-sig", "latin1", "cp1252"]:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc

    if last_error:
        raise last_error
    return pd.read_csv(path, low_memory=False)


def load_and_merge_csvs(csv_files: Iterable[Path]) -> pd.DataFrame:
    """Load every detected CSV and concatenate them into one DataFrame."""

    frames: List[pd.DataFrame] = []
    for csv_file in csv_files:
        frame = read_csv_safely(csv_file)
        if frame.empty:
            continue
        frame["source_file"] = csv_file.name
        inferred_year = infer_year_from_filename(csv_file)
        if inferred_year is not None:
            frame["source_year"] = inferred_year
        frames.append(frame)

    if not frames:
        raise FileNotFoundError("No readable CSV files were found after extraction.")

    return pd.concat(frames, ignore_index=True, sort=False)


def prepare_raw_dataset(force_download: bool = False) -> pd.DataFrame:
    """Load the raw dataset from a local CSV path instead of downloading it."""

    local_csv = Path(r"C:\Users\Yashonandan HM\Downloads\election_result_2009_2019.csv")
    if local_csv.exists():
        return read_csv_safely(local_csv)

    raise FileNotFoundError(
        f"Local dataset not found at {local_csv}. Please place the file there or update the path in src/utils.py."
    )


def save_json(payload: Dict[str, Any], path: Path) -> None:
    """Write JSON with stable formatting."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_handle:
        json.dump(to_json_safe(payload), file_handle, indent=2, ensure_ascii=False)


def load_json(path: Path, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load JSON if present, otherwise return a default dictionary."""

    if not path.exists():
        return default or {}
    with path.open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def save_joblib(obj: Any, path: Path) -> None:
    """Persist Python objects such as models, encoders, and scalers."""

    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> Any:
    """Load a joblib artifact and give a clear error if it is missing."""

    import joblib

    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")
    return joblib.load(path)


def to_json_safe(value: Any) -> Any:
    """Convert pandas and numpy values into JSON-serializable Python objects."""

    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if pd.isna(value):
        return None
    return value
