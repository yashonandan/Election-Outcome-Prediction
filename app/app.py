"""Streamlit frontend for the Election Outcome Prediction System."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import ElectionPredictor  # noqa: E402

DATA_PATH = ROOT_DIR / "data" / "processed" / "processed_loksabha_elections.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
TRAINING_SUMMARY_PATH = MODELS_DIR / "training_summary.json"
STYLES_PATH = Path(__file__).resolve().parent / "styles.css"

FIGURES_DIR = REPORTS_DIR / "figures"
SHAP_SUMMARY_PATH = FIGURES_DIR / "shap_summary_plot.png"
SHAP_BAR_PATH = FIGURES_DIR / "shap_bar_plot.png"
SHAP_CSV_PATH = REPORTS_DIR / "shap_feature_importance.csv"

# EDA plots
WINNING_PERCENTAGE_PLOT = FIGURES_DIR / "winning_percentage_by_party.png"
AGE_DISTRIBUTION_PLOT = FIGURES_DIR / "candidate_age_distribution.png"
HEATMAP_PLOT = FIGURES_DIR / "correlation_heatmap.png"
SEAT_DISTRIBUTION_PLOT = FIGURES_DIR / "party_wise_seat_distribution.png"

# ROC curve plots
ROC_DT_PLOT = FIGURES_DIR / "roc_curve_decision_tree.png"
ROC_RF_PLOT = FIGURES_DIR / "roc_curve_random_forest.png"
ROC_SVM_PLOT = FIGURES_DIR / "roc_curve_support_vector_machine.png"
ROC_XG_PLOT = FIGURES_DIR / "roc_curve_xgboost.png"

# -- Plotly theme for colorful light mode --
PLOTLY_LAYOUT = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#334155", family="Poppins, sans-serif", size=13),
    xaxis=dict(gridcolor="rgba(79,70,229,0.07)", zerolinecolor="rgba(79,70,229,0.07)"),
    yaxis=dict(gridcolor="rgba(79,70,229,0.07)", zerolinecolor="rgba(79,70,229,0.07)"),
    margin=dict(l=30, r=20, t=40, b=30),
    legend=dict(font=dict(color="#475569")),
)
CHART_COLORS = ["#4f46e5", "#0d9488", "#d97706", "#db2777", "#0284c7", "#ea580c", "#7c3aed", "#059669"]

st.set_page_config(
    page_title="Election Outcome Prediction System",
    page_icon="\U0001f5f3\ufe0f",
    layout="wide",
)


def load_css() -> None:
    """Load the external stylesheet."""
    if STYLES_PATH.exists():
        st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ── Data helpers ──────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load processed data for dashboard pages."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_predictor() -> ElectionPredictor | None:
    """Load the trained model once for the prediction page."""
    model_path = MODELS_DIR / "model.pkl"
    if not model_path.exists():
        return None
    return ElectionPredictor(model_dir=MODELS_DIR)


def load_model_comparison() -> pd.DataFrame:
    """Load the saved model comparison metrics for the Streamlit dashboard."""
    if MODEL_COMPARISON_PATH.exists():
        return pd.read_csv(MODEL_COMPARISON_PATH)
    return pd.DataFrame()


def load_training_summary() -> dict:
    """Load the saved training summary to show which model was selected."""
    if TRAINING_SUMMARY_PATH.exists():
        try:
            return json.loads(TRAINING_SUMMARY_PATH.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


# ── UI helpers ────────────────────────────────────────────

def show_missing_artifacts_message() -> None:
    """Tell users how to generate artifacts when opening the app first."""
    st.warning("Processed data and model artifacts are required. Run `python main.py` from the project root.")


def format_forecast_strength(confidence: float) -> str:
    """Format the model's forecast strength and cap display at 99.9%."""
    try:
        value = float(confidence)
    except (TypeError, ValueError):
        value = 0.0
    capped = min(max(value, 0.0), 0.999)
    return f"{capped:.1%}"


def comparison_reason(comparison_df: pd.DataFrame, summary: dict) -> str:
    """Produce a short explanation for why the best model was selected."""
    if comparison_df.empty:
        return "Model comparison results are not available yet. Run the full pipeline with `python main.py`."
    if "f1_score" in comparison_df.columns and "roc_auc" in comparison_df.columns:
        clean_df = comparison_df.copy()
        clean_df = clean_df.sort_values(by=["f1_score", "roc_auc", "accuracy"], ascending=False, na_position="last")
        top = clean_df.iloc[0]
        return (
            f"The selected model is {top['model']}. It achieved the highest F1 score ({top['f1_score'] * 100:.1f}%) "
            f"and strong ROC AUC ({top['roc_auc'] * 100:.1f}%), making it the best overall choice for balanced election prediction performance."
        )
    if summary.get("best_model"):
        return f"The selected model is {summary['best_model']} based on the saved training comparison metrics."
    return "A best model was selected automatically from the trained candidates using model evaluation metrics."


def section_header(text: str) -> None:
    """Render a styled section header with accent bar."""
    st.markdown(
        f'<div class="section-header">'
        f'<span class="accent-bar"></span>'
        f'<span class="section-text">{text}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def insight_box(title: str, body: str) -> None:
    """Render a styled insight/info box."""
    st.markdown(
        f'<div class="insight-box"><h4>{title}</h4><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


# ── Pages ─────────────────────────────────────────────────

def home_page(df: pd.DataFrame) -> None:
    """Home dashboard page."""

    if df.empty:
        show_missing_artifacts_message()
        return

    # Hero
    st.markdown('<h1 class="hero-title">Maharashtra Lok Sabha Dashboard</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        'A constituency-based election forecast powered by historical Lok Sabha results. '
        'Explore party performance, voter turnout trends, and data-backed predictions.'
        '</p>',
        unsafe_allow_html=True,
    )

    # ── Compute stats ──
    elections = sorted(df["year"].dropna().astype(int).unique()) if "year" in df.columns else []
    latest_year = elections[-1] if elections else "N/A"
    earliest_year = elections[0] if elections else None
    election_range = f"{earliest_year} → {latest_year}" if earliest_year else "N/A"
    total_constituencies = df["constituency"].nunique() if "constituency" in df.columns else 0
    total_parties = df["party"].nunique() if "party" in df.columns else 0

    if "turnout_percentage" in df.columns and df["turnout_percentage"].notna().any():
        avg_turnout = df["turnout_percentage"].dropna().mean()
    elif "total_vote" in df.columns and "total_voters" in df.columns:
        numeric_total_vote = pd.to_numeric(df["total_vote"].astype(str).str.replace(",", ""), errors="coerce")
        numeric_total_voters = pd.to_numeric(df["total_voters"].astype(str).str.replace(",", ""), errors="coerce")
        avg_turnout = ((numeric_total_vote / numeric_total_voters) * 100).dropna().mean()
    else:
        avg_turnout = None

    party_win_counts = (
        df[df["winner"] == 1].groupby("party")["winner"].count().sort_values(ascending=False)
        if "winner" in df.columns and "party" in df.columns else pd.Series(dtype="int64")
    )
    top_party = party_win_counts.index[0] if not party_win_counts.empty else "N/A"
    unique_winner_parties = int(df.loc[df["winner"] == 1, "party"].nunique()) if "winner" in df.columns and "party" in df.columns else 0

    # ── Overview metrics ──
    section_header("Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Constituencies", f"{total_constituencies:,}")
    col2.metric("Political Parties", f"{total_parties:,}")
    col3.metric("Election Range", election_range)

    col4, col5, col6 = st.columns(3)
    col4.metric("Avg. Turnout", f"{avg_turnout:.1f}%" if avg_turnout is not None else "N/A")
    col5.metric("Top Winning Party", top_party)
    col6.metric("Unique Winners", f"{unique_winner_parties:,}")

    insight_box(
        "Data Summary",
        "This dashboard is built on Maharashtra Lok Sabha results. "
        "It highlights party strength across seats, showcases the most successful winners, "
        "and helps you compare constituency performance over time."
    )

    st.markdown("---")

    # ── Top parties chart ──
    section_header("Top Parties by Wins")
    if not party_win_counts.empty:
        top_parties = party_win_counts.head(6).reset_index()
        top_parties.columns = ["Party", "Wins"]

        chart_col, table_col = st.columns([2.2, 1])
        with chart_col:
            fig = px.bar(
                top_parties, x="Party", y="Wins", color="Party",
                color_discrete_sequence=CHART_COLORS,
                text="Wins",
            )
            fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=380)
            fig.update_traces(
                textposition="outside", textfont_size=13, textfont_weight=700,
                marker_line_width=0, opacity=0.9,
            )
            st.plotly_chart(fig, width="stretch")
        with table_col:
            st.markdown("<br>", unsafe_allow_html=True)
            st.dataframe(
                top_parties.style.background_gradient(subset=["Wins"], cmap="Purples"),
                hide_index=True, width="stretch",
            )
    else:
        st.info("Party win data is not available.")

    st.markdown("---")

    # ── Sample data ──
    section_header("Recent Election Records")
    insight_box(
        "Dataset Preview",
        "Preview the historical dataset used for constituency predictions. "
        "The table surfaces recent vote performance across constituencies."
    )
    display_df = df.drop(columns=[c for c in ["gender", "source_file"] if c in df.columns])
    st.dataframe(display_df.head(12), width="stretch", hide_index=True)


def analysis_page(df: pd.DataFrame) -> None:
    """Exploratory Data Analysis (EDA) page."""
    if df.empty:
        show_missing_artifacts_message()
        return

    st.markdown('<h1 class="hero-title">Dataset Analysis</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        'Exploratory analysis of voter turnout, seat distribution, and party dynamics for Lok Sabha elections in Maharashtra.'
        '</p>',
        unsafe_allow_html=True,
    )

    # Grid of figures
    col1, col2 = st.columns(2)

    with col1:
        section_header("Winning Percentage by Party")
        if WINNING_PERCENTAGE_PLOT.exists():
            st.image(str(WINNING_PERCENTAGE_PLOT), use_container_width=True)
            st.caption("Distribution of candidate win rates across major political parties.")
        else:
            st.warning("Winning percentage chart not found. Run `python main.py --visualizations` to generate.")

        section_header("Party-Wise Seat Distribution")
        if SEAT_DISTRIBUTION_PLOT.exists():
            st.image(str(SEAT_DISTRIBUTION_PLOT), use_container_width=True)
            st.caption("Total seats won by political parties across historical Lok Sabha elections.")
        else:
            st.warning("Seat distribution chart not found. Run `python main.py --visualizations` to generate.")

    with col2:
        section_header("Feature Correlation Heatmap")
        if HEATMAP_PLOT.exists():
            st.image(str(HEATMAP_PLOT), use_container_width=True)
            st.caption("Correlation matrix between voter turnout, candidate votes, and demographic factors.")
        else:
            st.warning("Correlation heatmap not found. Run `python main.py --visualizations` to generate.")


def performance_page(df: pd.DataFrame, summary: dict) -> None:
    """Model Performance and benchmarking page."""
    if df.empty:
        show_missing_artifacts_message()
        return

    st.markdown('<h1 class="hero-title">Model Performance</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        'Performance metrics comparison across trained machine learning classifiers, '
        'including evaluation rationales and ROC analysis.'
        '</p>',
        unsafe_allow_html=True,
    )

    comparison_df = load_model_comparison()

    if comparison_df.empty:
        st.warning("Model comparison results are not available. Run the full pipeline with `python main.py`.")
        return

    sorted_df = comparison_df.sort_values(
        by=["f1_score", "roc_auc", "accuracy"], ascending=False, na_position="last"
    )

    # Grouped bar for visual comparison
    metrics_for_chart = sorted_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]].copy()
    melted = metrics_for_chart.melt(id_vars="model", var_name="Metric", value_name="Score")
    melted["Score"] = melted["Score"] * 100

    fig_comp = px.bar(
        melted, x="Metric", y="Score", color="model",
        barmode="group", color_discrete_sequence=CHART_COLORS,
        labels={"Score": "Score (%)", "model": "Model"},
        title="Model Performance Comparison",
        text=melted["Score"].apply(lambda v: f"{v:.1f}%"),
    )
    comp_layout = {**PLOTLY_LAYOUT, "legend": dict(font=dict(color="#475569"), orientation="h", y=-0.2)}
    fig_comp.update_layout(**comp_layout, height=400, title_font_size=15)
    fig_comp.update_traces(textposition="outside", textfont_size=10, marker_line_width=0)
    st.plotly_chart(fig_comp, width="stretch")

    # Formatted table
    display_df = sorted_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "cross_validation_f1"]].copy()
    display_df["accuracy"] = display_df["accuracy"].map(lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A")
    display_df["precision"] = display_df["precision"].map(lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A")
    display_df["recall"] = display_df["recall"].map(lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A")
    display_df["f1_score"] = display_df["f1_score"].map(lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A")
    display_df["roc_auc"] = display_df["roc_auc"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "N/A")
    display_df["cross_validation_f1"] = display_df["cross_validation_f1"].map(lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A")
    display_df.columns = ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "CV F1"]
    st.dataframe(display_df.reset_index(drop=True), width="stretch", hide_index=True)

    best = summary.get("best_model") or sorted_df.iloc[0]["model"]
    reason = comparison_reason(sorted_df, summary)

    st.markdown(
        f'<div class="rationale-container">'
        f'<div class="rationale-item"><span class="rationale-badge winner">Model</span><strong>Selected Model:</strong> <span class="val-text">{best}</span></div>'
        f'<div class="rationale-item"><span class="rationale-badge logic">Rationale</span><strong>Rationale:</strong> <span class="val-text">{reason}</span></div>'
        f'<div class="rationale-item"><span class="rationale-badge criteria">Criteria</span><strong>Criteria:</strong> <span class="val-text">F1 score is prioritized for balanced winner/non-winner classification, followed by ROC AUC and accuracy.</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── ROC Curves Section ──
    st.markdown("---")
    section_header("ROC Curves (Receiver Operating Characteristic)")
    st.caption("The ROC curve indicates the true positive rate versus false positive rate at various thresholds. Larger Area Under the Curve (ROC AUC) indicates a more capable model.")

    roc_col1, roc_col2 = st.columns(2)
    with roc_col1:
        if ROC_RF_PLOT.exists():
            st.image(str(ROC_RF_PLOT), caption="Random Forest ROC Curve", use_container_width=True)
        if ROC_DT_PLOT.exists():
            st.image(str(ROC_DT_PLOT), caption="Decision Tree ROC Curve", use_container_width=True)
    with roc_col2:
        if ROC_XG_PLOT.exists():
            st.image(str(ROC_XG_PLOT), caption="XGBoost ROC Curve", use_container_width=True)
        elif ROC_SVM_PLOT.exists():
            st.image(str(ROC_SVM_PLOT), caption="SVM ROC Curve", use_container_width=True)
        else:
            # Fallback to whatever exists
            available_rocs = list(FIGURES_DIR.glob("roc_curve_*.png"))
            for roc in available_rocs:
                if "random_forest" not in roc.name and "decision_tree" not in roc.name:
                    st.image(str(roc), caption=f"{roc.stem.replace('roc_curve_', '').replace('_', ' ').title()} ROC Curve", use_container_width=True)
                    break


def explainability_page() -> None:
    """Model Explainability page with SHAP features."""
    st.markdown('<h1 class="hero-title">Model Explainability</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        'SHAP (SHapley Additive exPlanations) values decompose the model predictions '
        'to quantify how much each historical feature contributes to forecasting a win.'
        '</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="insight-box" style="margin-bottom: 2rem;">'
        '<h4>What is SHAP and How Does it Work?</h4>'
        '<p style="margin: 0; font-size: 0.9rem; color: #475569; line-height: 1.5;">'
        '<strong>SHAP (SHapley Additive exPlanations)</strong> is a game-theoretic approach used to explain the output '
        'of machine learning models. It connects optimal credit allocation with local explanations using classical '
        'Shapley values from game theory. By treating each feature (such as historical vote percentage, voter turnout, '
        'or party margin) as a "player" in a coalition, SHAP calculates the marginal contribution of that feature '
        'to the model\'s final prediction. This allows us to transparently see which specific variables are pushing '
        'predictions towards a "Win" or a "Loss" classification, turning complex "black-box" models into auditable and interpretable systems.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        section_header("SHAP Summary Plot")
        if SHAP_SUMMARY_PATH.exists():
            st.image(str(SHAP_SUMMARY_PATH), use_container_width=True)
            st.caption("SHAP summary plot showing feature value impacts on predictions. Indigo/pink indicators represent feature magnitudes.")
        else:
            st.info("SHAP summary plot is not generated. Pass `--shap` to `main.py` to create explainability plots.")

    with col2:
        section_header("SHAP Feature Importance (Bar)")
        if SHAP_BAR_PATH.exists():
            st.image(str(SHAP_BAR_PATH), use_container_width=True)
            st.caption("Mean absolute SHAP value representing the absolute impact ranking of each feature.")
        else:
            st.info("SHAP bar plot is not generated.")

    st.markdown("---")
    section_header("SHAP Feature Importance Metrics")
    insight_box(
        "Feature Attribution Scores",
        "The table displays the exact numeric SHAP values. Features with higher 'mean_abs_shap' "
        "have a larger mathematical influence on whether a candidate is predicted as a winner."
    )
    if SHAP_CSV_PATH.exists():
        try:
            shap_df = pd.read_csv(SHAP_CSV_PATH)
            # format values nicely
            if "mean_abs_shap" in shap_df.columns:
                shap_df["mean_abs_shap"] = shap_df["mean_abs_shap"].map(lambda v: f"{v:.5f}")
            st.dataframe(shap_df, width="stretch", hide_index=True)
        except Exception as e:
            st.error(f"Error reading SHAP metrics: {e}")
    else:
        st.warning("SHAP feature importance CSV data not found. Run the training pipeline with `--shap` to generate.")


def prediction_page(predictor: ElectionPredictor | None, df: pd.DataFrame) -> None:
    """Constituency-level party prediction page."""

    # Hero
    st.markdown('<h1 class="hero-title">Predict Winning Party</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        'Choose a constituency and get a data-backed party forecast, '
        'forecast strength indicator, and historical seat intelligence.'
        '</p>',
        unsafe_allow_html=True,
    )

    if predictor is None:
        show_missing_artifacts_message()
        return
    if df.empty:
        st.warning("Processed dataset is missing. Run `python main.py` to prepare the data.")
        return

    sel_col, chip_col = st.columns([3, 1])
    with sel_col:
        constituency_options = sorted(df["constituency"].dropna().astype(str).unique())
        constituency = st.selectbox("Select Constituency", constituency_options)
    with chip_col:
        st.markdown(
            f'<div style="padding-top:1.6rem">'
            f'<span class="info-chip indigo">{len(df):,} rows</span> &nbsp;'
            f'<span class="info-chip teal">{df["party"].nunique() if "party" in df.columns else 0} parties</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    submitted = st.button("Predict Winner", width="stretch")

    if not submitted:
        st.info("Pick a constituency above and click **Predict Winner** to see the forecast and historical trends.")
    else:
        result = predictor.predict_constituency(constituency, df)
        history = df[df["constituency"].astype(str).str.strip().str.lower() == constituency.strip().lower()].copy()
        history["year"] = pd.to_numeric(history["year"], errors="coerce").astype("Int64")
        if "turnout_percentage" not in history.columns and "total_vote" in history.columns and "total_voters" in history.columns:
            history["turnout_percentage"] = (
                pd.to_numeric(history["total_vote"].astype(str).str.replace(",", ""), errors="coerce")
                / pd.to_numeric(history["total_voters"], errors="coerce")
            ) * 100

        # ── Prediction Result ──
        st.markdown("---")
        section_header("Prediction Result")

        with st.container(border=True):
            res_col, score_col = st.columns([2, 1])
            res_col.metric("Predicted Winning Party", result["predicted_party"])
            score_col.metric("Forecast Strength", format_forecast_strength(result["confidence"]))
            st.caption(
                "Forecast Strength indicates the model's estimated probability the selected party "
                "will win this seat. Capped at 99.9% for conservative presentation."
            )

        # Top probabilities
        if result["top_party_probabilities"]:
            party_probs = pd.DataFrame(result["top_party_probabilities"])
            prob_fig = px.bar(
                party_probs, x="party", y="win_probability",
                color="party", color_discrete_sequence=CHART_COLORS,
                text=party_probs["win_probability"].apply(lambda v: f"{v:.1%}"),
                labels={"party": "Party", "win_probability": "Win Probability"},
            )
            prob_fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=280,
                                   title="Top Party Probabilities", title_font_size=15)
            prob_fig.update_traces(textposition="outside", marker_line_width=0, opacity=0.9)
            st.plotly_chart(prob_fig, width="stretch")

        insight_box(
            "Model Insight",
            "The strongest party candidate is highlighted above, using recent constituency history "
            "and party performance to shape the forecast."
        )

        # ── Historical Results ──
        if history.empty:
            st.warning("No historical constituency data is available.")
        else:
            st.markdown("---")
            section_header("Historical Results")

            latest_years = sorted(history["year"].dropna().astype(int).unique())
            selected_years = [y for y in [2009, 2014, 2019] if y in latest_years]
            if selected_years:
                summary_rows = []
                for year in selected_years:
                    year_data = history[history["year"] == year].copy()
                    if year_data.empty:
                        continue
                    winner = year_data.loc[year_data["winner"] == 1].sort_values("votes", ascending=False).head(1)
                    runner_up = year_data.loc[year_data["winner"] == 0].sort_values("votes", ascending=False).head(1)
                    if winner.empty:
                        continue
                    w = winner.iloc[0]
                    summary_rows.append({
                        "Year": year,
                        "Winner": w["party"],
                        "Winner Vote %": f"{w.get('vote_percentage', 0.0):.1f}%",
                        "Runner-up": runner_up.iloc[0]["party"] if not runner_up.empty else "—",
                        "Margin": f"{(w.get('vote_percentage', 0.0) - runner_up.iloc[0].get('vote_percentage', 0.0)):.1f}%" if not runner_up.empty else "—",
                        "Turnout": f"{year_data['turnout_percentage'].dropna().max():.1f}%" if "turnout_percentage" in year_data.columns else "—",
                    })
                if summary_rows:
                    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
            else:
                st.write("No standard 2009/2014/2019 history is available for this constituency.")

            # ── Trend Analysis ──
            st.markdown("---")
            section_header("Trend Analysis")

            trend_year = history[history["year"].notna()].copy()
            if not trend_year.empty:
                trend_year["year"] = trend_year["year"].astype(int)

                # Vote share + Turnout side by side
                trend_col1, trend_col2 = st.columns(2)

                with trend_col1:
                    vote_trend = (
                        trend_year.groupby(["year", "party"])["vote_percentage"]
                        .max().reset_index()
                    )
                    if not vote_trend.empty:
                        fig_area = px.area(
                            vote_trend, x="year", y="vote_percentage", color="party",
                            color_discrete_sequence=CHART_COLORS,
                            labels={"vote_percentage": "Vote %", "year": "Year", "party": "Party"},
                            title="Vote Share Trend",
                        )
                        fig_area.update_layout(**PLOTLY_LAYOUT, height=340, title_font_size=14)
                        fig_area.update_traces(line=dict(width=2), opacity=0.7)
                        st.plotly_chart(fig_area, width="stretch")

                with trend_col2:
                    if "turnout_percentage" in trend_year.columns:
                        turnout_df = trend_year.groupby("year")["turnout_percentage"].max().reset_index()
                        fig_turnout = px.line(
                            turnout_df, x="year", y="turnout_percentage",
                            labels={"turnout_percentage": "Turnout %", "year": "Year"},
                            title="Turnout Trend", markers=True,
                        )
                        fig_turnout.update_traces(
                            line=dict(color="#0d9488", width=3),
                            marker=dict(size=10, color="#0b7a70", line=dict(width=2, color="#fff")),
                        )
                        fig_turnout.update_layout(**PLOTLY_LAYOUT, height=340, title_font_size=14)
                        st.plotly_chart(fig_turnout, width="stretch")
                    else:
                        st.info("Turnout data is not available for this constituency yet.")

                # Winning margin
                margin_rows = []
                for year, yd in trend_year.groupby("year"):
                    top_two = yd.sort_values("vote_percentage", ascending=False).head(2)
                    if len(top_two) < 2:
                        continue
                    margin_rows.append({"year": year, "margin": float(top_two.iloc[0]["vote_percentage"] - top_two.iloc[1]["vote_percentage"])})
                if margin_rows:
                    margin_df = pd.DataFrame(margin_rows)
                    fig_margin = px.bar(
                        margin_df, x="year", y="margin",
                        color="margin", color_continuous_scale=["#ddd6fe", "#4f46e5"],
                        labels={"margin": "Margin %", "year": "Year"},
                        title="Winning Margin by Year", text=margin_df["margin"].apply(lambda v: f"{v:.1f}%"),
                    )
                    fig_margin.update_layout(**PLOTLY_LAYOUT, height=300, title_font_size=14,
                                             showlegend=False, coloraxis_showscale=False)
                    fig_margin.update_traces(textposition="outside", marker_line_width=0)
                    st.plotly_chart(fig_margin, width="stretch")

            # ── Seat Strength ──
            st.markdown("---")
            section_header("Seat Strength")

            win_counts = (
                history[history["winner"] == 1].groupby("party")["winner"].count().sort_values(ascending=False)
            )
            if not win_counts.empty:
                strength_df = win_counts.reset_index()
                strength_df.columns = ["Party", "Wins"]

                str_col1, str_col2 = st.columns([2, 1])
                with str_col1:
                    fig_str = px.bar(
                        strength_df, x="Party", y="Wins", color="Party",
                        color_discrete_sequence=CHART_COLORS,
                        text="Wins",
                    )
                    fig_str.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=300)
                    fig_str.update_traces(textposition="outside", marker_line_width=0, opacity=0.9)
                    st.plotly_chart(fig_str, width="stretch")
                with str_col2:
                    st.dataframe(
                        strength_df.style.background_gradient(subset=["Wins"], cmap="Purples"),
                        hide_index=True, width="stretch",
                    )
            else:
                st.info("No historical wins recorded for this constituency.")

            # ── Explanation ──
            st.markdown("---")
            section_header("Why This Party Was Predicted")

            explanations = result.get("top_factors", [])
            if explanations:
                factors_html = "".join(
                    f'<div class="factor-item"><span class="factor-dot"></span>{f}</div>'
                    for f in explanations
                )
                st.markdown(factors_html, unsafe_allow_html=True)
            else:
                st.write("The prediction is based on the model's training over historical constituency election results.")

            if not win_counts.empty:
                top_winner = win_counts.index[0]
                top_wins = int(win_counts.iloc[0])
                insight_box(
                    "Historical Context",
                    f"Historically, {top_winner} has won this seat {top_wins} time(s), "
                    f"so the model also weighs party strength in this constituency."
                )


# ── Main ──────────────────────────────────────────────────

def main() -> None:
    """Route between dashboard pages."""
    load_css()
    df = load_dataset()
    predictor = load_predictor()

    # Brand Header
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">
                <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M12 2L2 22H22L12 2Z" fill="url(#brandGrad)" />
                    <defs>
                        <linearGradient id="brandGrad" x1="2" y1="22" x2="12" y2="2" gradientUnits="userSpaceOnUse">
                            <stop offset="0%" stop-color="#6366f1" />
                            <stop offset="100%" stop-color="#a855f7" />
                        </linearGradient>
                    </defs>
                </svg>
            </div>
            <div class="brand-text">
                <span class="brand-name">VOTECAST</span>
                <span class="brand-tag">Electoral Analytics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Dataset Analysis",
            "Winner Prediction",
            "Model Performance",
            "Model Explainability",
        ],
    )

    # Decorative sidebar card
    st.sidebar.markdown(
        """
        <div class="sidebar-card">
            <h5>Dataset Scope</h5>
            <div class="card-meta">
                <div class="meta-item">
                    <span class="meta-label">State:</span>
                    <span class="meta-value">Maharashtra</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Scope:</span>
                    <span class="meta-value">Lok Sabha</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Status:</span>
                    <span class="meta-value accent">Production Ready</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    training_summary = load_training_summary()

    if page == "Overview":
        home_page(df)
    elif page == "Dataset Analysis":
        analysis_page(df)
    elif page == "Winner Prediction":
        prediction_page(predictor, df)
    elif page == "Model Performance":
        performance_page(df, training_summary)
    elif page == "Model Explainability":
        explainability_page()


if __name__ == "__main__":
    main()
