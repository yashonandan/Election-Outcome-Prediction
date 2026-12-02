"""Prediction helpers used by the Streamlit application and external callers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.preprocessing import MODEL_FEATURES, NUMERIC_FEATURES
from src.utils import get_project_paths, load_joblib, load_json


def _humanize_feature_name(feature: str) -> str:
    """Convert transformed model feature names into readable labels."""

    cleaned = re.sub(r"^(numeric|categorical)__", "", feature)
    for prefix in ["state_", "constituency_", "party_", "gender_", "education_"]:
        if cleaned.startswith(prefix):
            return f"{prefix[:-1].replace('_', ' ').title()} = {cleaned[len(prefix):]}"
    return cleaned.replace("_", " ").title()


class ElectionPredictor:
    """Load model artifacts and produce candidate win predictions."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        paths = get_project_paths()
        self.model_dir = model_dir or paths.models
        self.model = load_joblib(self.model_dir / "model.pkl")
        self.schema = load_json(self.model_dir / "feature_schema.json") if (self.model_dir / "feature_schema.json").exists() else {}
        self.feature_importance = self._load_feature_importance()

    def _load_feature_importance(self) -> pd.DataFrame:
        """Load model importance if available."""

        model_path = self.model_dir / "feature_importance.csv"
        if model_path.exists():
            return pd.read_csv(model_path)
        return pd.DataFrame()

    def build_input_frame(self, input_data: Dict[str, object]) -> pd.DataFrame:
        """Align user input to the exact schema expected by the trained pipeline."""

        defaults = self.schema.get("defaults", {})
        row: Dict[str, object] = {}
        for feature in self.schema.get("model_features", MODEL_FEATURES):
            value = input_data.get(feature, defaults.get(feature))
            if feature == "vote_percentage" and input_data.get("vote_percentage") is None:
                votes = pd.to_numeric(input_data.get("votes"), errors="coerce")
                total_voters = pd.to_numeric(input_data.get("total_voters"), errors="coerce")
                value = (votes / total_voters * 100) if pd.notna(votes) and pd.notna(total_voters) and total_voters > 0 else 0.0
            if feature in NUMERIC_FEATURES:
                value = pd.to_numeric(value, errors="coerce")
                if pd.isna(value):
                    value = defaults.get(feature, 0.0)
                value = float(value)
            else:
                value = "Unknown" if value is None or str(value).strip() == "" else str(value)
            row[feature] = value
        return pd.DataFrame([row])

    def _score_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Score candidate rows with the trained model and return win probabilities."""

        candidates = candidates.reset_index(drop=True).copy()
        if candidates.empty:
            return candidates

        frames = [self.build_input_frame(row.to_dict()) for _, row in candidates.iterrows()]
        input_frame = pd.concat(frames, ignore_index=True)
        probabilities = self.model.predict_proba(input_frame)[:, 1]
        candidates["win_probability"] = probabilities
        return candidates

    def predict_constituency(self, constituency: str, data: pd.DataFrame) -> Dict[str, object]:
        """Predict the winning party for a constituency using candidate-level probabilities."""

        history = data[data["constituency"].astype(str).str.strip().str.lower() == constituency.strip().lower()].copy()
        if history.empty:
            raise ValueError(f"No data available for constituency '{constituency}'.")

        latest_year = int(history["year"].max()) if "year" in history.columns else None
        latest_candidates = history[history["year"] == latest_year].copy() if latest_year is not None else history.copy()
        if latest_candidates.empty:
            latest_candidates = history.copy()

        scored = self._score_candidates(latest_candidates)

        party_scores = (
            scored.groupby("party", dropna=False)["win_probability"]
            .max()
            .sort_values(ascending=False)
        )
        
        total_prob = party_scores.sum()
        if total_prob > 0:
            party_scores = party_scores / total_prob

        top_party_probs = [
            {"party": str(party), "win_probability": float(prob)}
            for party, prob in party_scores.head(3).items()
        ]

        predicted_party = top_party_probs[0]["party"] if top_party_probs else "Unknown"
        predicted_probability = top_party_probs[0]["win_probability"] if top_party_probs else 0.0

        return {
            "constituency": constituency,
            "latest_year": latest_year,
            "predicted_party": predicted_party,
            "predicted_probability": predicted_probability,
            "confidence": float(predicted_probability),
            "top_party_probabilities": top_party_probs,
            "candidate_probabilities": scored.sort_values("win_probability", ascending=False).to_dict(orient="records"),
            "top_factors": self.top_factors(limit=5),
        }

    def top_factors(self, limit: int = 5) -> List[str]:
        """Return readable top global factors influencing the saved model."""

        if self.feature_importance.empty:
            return []
        frame = self.feature_importance.sort_values("importance", ascending=False).head(limit)
        return [_humanize_feature_name(str(feature)) for feature in frame["feature"]]

    def predict_single(self, input_data: Dict[str, object]) -> Dict[str, object]:
        """Predict whether a candidate is likely to win."""

        input_frame = self.build_input_frame(input_data)
        probability = float(self.model.predict_proba(input_frame)[0][1])
        prediction = int(probability >= 0.5)
        confidence = max(probability, 1 - probability)
        return {
            "predicted_winner": "Yes" if prediction == 1 else "No",
            "winning_probability": probability,
            "confidence_score": confidence,
            "top_factors": self.top_factors(),
        }


def predict_candidate(input_data: Dict[str, object]) -> Dict[str, object]:
    """Convenience function for one-off predictions."""

    return ElectionPredictor().predict_single(input_data)
