"""Command-line entry point for the complete election prediction pipeline."""

from __future__ import annotations

import argparse
import logging

from src.preprocessing import preprocess_election_data, save_processed_outputs
from src.train import train_and_compare_models
from src.utils import ensure_directories, prepare_raw_dataset, save_json, setup_logging
from src.visualization import generate_all_visualizations


def parse_args() -> argparse.Namespace:
    """Parse pipeline options."""

    parser = argparse.ArgumentParser(description="Election Outcome Prediction System")
    parser.add_argument("--force-download", action="store_true", help="Download and extract the dataset again.")
    parser.add_argument("--visualizations", action="store_true", help="Generate chart visualizations.")
    parser.add_argument("--shap", action="store_true", help="Generate SHAP interpretability plots.")
    return parser.parse_args()


def main() -> None:
    """Run data preparation, EDA, visualization, model training, and artifact saving."""

    args = parse_args()
    logger = setup_logging(logging.INFO)
    paths = ensure_directories()

    logger.info("Loading raw Lok Sabha election data")
    raw_df = prepare_raw_dataset(force_download=args.force_download)

    logger.info("Cleaning and preprocessing dataset")
    processed_df = preprocess_election_data(raw_df)
    save_processed_outputs(processed_df, paths.processed_data)

    if args.visualizations:
        logger.info("Generating visualizations")
        visualizations = generate_all_visualizations(processed_df, paths.figures)
        save_json(visualizations, paths.reports / "visualization_manifest.json")
    else:
        logger.info("Skipping visualizations")

    logger.info("Training and comparing machine learning models")
    result = train_and_compare_models(
        processed_df=processed_df,
        models_dir=paths.models,
        reports_dir=paths.reports,
        skip_shap=not args.shap,
    )

    comparison = result["comparison"]
    print("\nModel Comparison")
    print(comparison[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "cross_validation_f1"]])
    print(f"\nBest model: {result['best_model']}")
    print(f"Saved model: {result['model_path']}")
    print("\nRun the Streamlit app with:")
    print("streamlit run app/app.py")


if __name__ == "__main__":
    main()

