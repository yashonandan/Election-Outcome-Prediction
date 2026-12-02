"""Visualization utilities for election analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns


LOGGER = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


def _save_matplotlib(path: Path) -> None:
    """Save the active matplotlib figure with consistent quality."""

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def _winner_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return winners if a winner column exists, otherwise all rows."""

    if "winner" in df.columns:
        winners = df[df["winner"] == 1]
        return winners if not winners.empty else df
    return df


def party_wise_seat_distribution(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate party-wise seat distribution among winners."""

    winners = _winner_frame(df)
    seats = winners["party"].value_counts().head(20)
    seats_df = seats.rename_axis("party").reset_index(name="seats")
    plt.figure(figsize=(12, 7))
    sns.barplot(data=seats_df, x="seats", y="party", hue="party", palette="viridis", legend=False)
    plt.xlabel("Seats Won")
    plt.ylabel("Party")
    plt.title("Party-wise Seat Distribution")
    path = figures_dir / "party_wise_seat_distribution.png"
    _save_matplotlib(path)
    return path


def state_wise_election_analysis(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate state-wise winning seat counts."""

    winners = _winner_frame(df)
    state_counts = winners["state"].value_counts().head(25)
    state_df = state_counts.rename_axis("state").reset_index(name="winning_candidates")
    plt.figure(figsize=(12, 8))
    sns.barplot(data=state_df, x="winning_candidates", y="state", hue="state", palette="mako", legend=False)
    plt.xlabel("Winning Candidates")
    plt.ylabel("State")
    plt.title("State-wise Election Analysis")
    path = figures_dir / "state_wise_election_analysis.png"
    _save_matplotlib(path)
    return path


def constituency_analysis(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate a Plotly constituency-level analysis by total votes."""

    if "votes" in df.columns:
        data = df.groupby("constituency", as_index=False)["votes"].sum().nlargest(30, "votes")
        fig = px.bar(data, x="votes", y="constituency", orientation="h", title="Top Constituencies by Votes")
    else:
        data = df["constituency"].value_counts().head(30).reset_index()
        data.columns = ["constituency", "candidate_count"]
        fig = px.bar(data, x="candidate_count", y="constituency", orientation="h", title="Top Constituencies by Candidates")

    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=760)
    path = figures_dir / "constituency_analysis.html"
    fig.write_html(path)
    return path


def vote_share_distribution(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate vote share distribution."""

    plt.figure(figsize=(10, 6))
    sns.histplot(df["vote_percentage"], bins=40, kde=True, color="#2a9d8f")
    plt.xlabel("Vote Percentage")
    plt.ylabel("Candidate Count")
    plt.title("Vote Share Distribution")
    path = figures_dir / "vote_share_distribution.png"
    _save_matplotlib(path)
    return path


def candidate_votes_distribution(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate candidate vote-count distribution."""

    plt.figure(figsize=(10, 6))
    sns.histplot(df["votes"], bins=40, kde=True, color="#577590")
    plt.xlabel("Candidate Votes")
    plt.ylabel("Candidate Count")
    plt.title("Candidate Votes Distribution")
    path = figures_dir / "candidate_votes_distribution.png"
    _save_matplotlib(path)
    return path


def winning_percentage_by_party(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate winning percentage by party."""

    party_stats = (
        df.groupby("party")
        .agg(contests=("party", "size"), wins=("winner", "sum"))
        .assign(winning_percentage=lambda data: (data["wins"] / data["contests"]) * 100)
        .query("contests >= 3")
        .sort_values("winning_percentage", ascending=False)
        .head(20)
    )
    plt.figure(figsize=(12, 7))
    sns.barplot(x=party_stats["winning_percentage"], y=party_stats.index, palette="flare")
    plt.xlabel("Winning Percentage")
    plt.ylabel("Party")
    plt.title("Winning Percentage by Party")
    path = figures_dir / "winning_percentage_by_party.png"
    _save_matplotlib(path)
    return path


def correlation_heatmap(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate correlation heatmap for numeric election features."""

    numeric_df = df.select_dtypes(include="number").copy()
    numeric_df = numeric_df.loc[:, numeric_df.nunique(dropna=True) > 1]
    if numeric_df.shape[1] < 2:
        numeric_df = pd.DataFrame({"winner": df["winner"], "vote_percentage": df["vote_percentage"]})

    plt.figure(figsize=(11, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap")
    path = figures_dir / "correlation_heatmap.png"
    _save_matplotlib(path)
    return path


def top_parties_by_votes(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Generate a Plotly chart for top parties by total votes."""

    if "votes" in df.columns:
        data = df.groupby("party", as_index=False)["votes"].sum().nlargest(25, "votes")
        fig = px.bar(data, x="party", y="votes", title="Top Parties by Votes", color="votes")
    else:
        data = df["party"].value_counts().head(25).reset_index()
        data.columns = ["party", "candidate_count"]
        fig = px.bar(data, x="party", y="candidate_count", title="Top Parties by Candidate Count")

    fig.update_layout(xaxis_tickangle=-45, height=650)
    path = figures_dir / "top_parties_by_votes.html"
    fig.write_html(path)
    return path


def generate_all_visualizations(df: pd.DataFrame, figures_dir: Path) -> Dict[str, str]:
    """Generate all required Matplotlib, Seaborn, and Plotly visualizations."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Generating election visualizations in %s", figures_dir)

    outputs = {
        "party_wise_seat_distribution": party_wise_seat_distribution(df, figures_dir),
        "state_wise_election_analysis": state_wise_election_analysis(df, figures_dir),
        "constituency_analysis": constituency_analysis(df, figures_dir),
        "vote_share_distribution": vote_share_distribution(df, figures_dir),
        "candidate_votes_distribution": candidate_votes_distribution(df, figures_dir),
        "winning_percentage_by_party": winning_percentage_by_party(df, figures_dir),
        "correlation_heatmap": correlation_heatmap(df, figures_dir),
        "top_parties_by_votes": top_parties_by_votes(df, figures_dir),
    }
    return {name: str(path) for name, path in outputs.items()}
