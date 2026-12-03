import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.data.pipeline import (
    build_multi_stock_dataset as build_pipeline_datasets,
)
from app.data.features import build_multi_stock_features
from app.ml.dataset import prepare_training_data


def load_training_dataset(
    symbols: list[str],
    target: str = "Target_Next_Day_Return",
):
    """Load pipeline-adjusted stock data and prepare ML samples."""

    normalized_symbols = list(dict.fromkeys(
        symbol.strip().upper()
        for symbol in symbols
    ))

    if not normalized_symbols:
        raise ValueError("At least one stock symbol is required.")

    stock_frames, report = build_pipeline_datasets(
        normalized_symbols
    )

    if report["failed"]:
        details = "; ".join(
            f"{symbol}: {error}"
            for symbol, error in report["failed"].items()
        )
        raise RuntimeError(
            f"Failed to build requested stock datasets: {details}"
        )

    if not stock_frames:
        raise ValueError("The pipeline returned no stock datasets.")

    feature_data = build_multi_stock_features(stock_frames)

    X, y, metadata = prepare_training_data(
        feature_data,
        target=target,
        allowed_symbols=normalized_symbols,
    )

    return X, y, metadata


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    metadata: pd.DataFrame,
):
    """
    Split samples chronologically into 70% train,
    15% validation, and 15% test.

    A sample is excluded from an earlier partition when its
    target endpoint reaches the next partition's start date.
    """

    if not (len(X) == len(y) == len(metadata)):
        raise ValueError(
            "X, y, and metadata must have equal lengths."
        )

    if len(X) < 20:
        raise ValueError(
            "Not enough records for chronological splitting."
        )

    required = {"published_date", "target_date"}

    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            "Leakage-safe splitting requires metadata columns: "
            f"{sorted(missing)}"
        )

    dates = metadata["published_date"]
    target_dates = metadata["target_date"]

    if dates.isna().any() or target_dates.isna().any():
        raise ValueError(
            "Decision dates and target endpoint dates cannot be missing."
        )

    unique_dates = pd.DatetimeIndex(
        pd.to_datetime(dates).unique()
    ).sort_values()

    if len(unique_dates) < 20:
        raise ValueError(
            "Not enough unique dates for chronological splitting."
        )

    train_end = int(len(unique_dates) * 0.70)
    validation_end = int(len(unique_dates) * 0.85)

    if train_end == 0 or validation_end <= train_end:
        raise ValueError("Insufficient dates for chronological splitting.")

    validation_start = unique_dates[train_end]
    test_start = unique_dates[validation_end]

    # Training samples must finish before validation begins.
    train_mask = (
        (dates < validation_start)
        & (target_dates < validation_start)
    )

    # Validation samples must finish before the test period begins.
    validation_mask = (
        (dates >= validation_start)
        & (dates < test_start)
        & (target_dates < test_start)
    )

    # Test samples begin at the test boundary.
    test_mask = dates >= test_start

    if not train_mask.any():
        raise ValueError(
            "No training samples remain after target-date purging."
        )

    if not validation_mask.any():
        raise ValueError(
            "No validation samples remain after target-date purging."
        )

    if not test_mask.any():
        raise ValueError("No test samples remain.")

    return {
        "X_train": X.loc[train_mask].copy(),
        "y_train": y.loc[train_mask].copy(),
        "X_validation": X.loc[validation_mask].copy(),
        "y_validation": y.loc[validation_mask].copy(),
        "X_test": X.loc[test_mask].copy(),
        "y_test": y.loc[test_mask].copy(),
        "train_dates": metadata.loc[train_mask].copy(),
        "validation_dates": metadata.loc[validation_mask].copy(),
        "test_dates": metadata.loc[test_mask].copy(),
    }


def build_linear_regression_model():
    """Create a model whose scaler is fitted only on training data."""

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])


def evaluate_regression(
    actual: pd.Series,
    predicted: np.ndarray,
):
    """Calculate regression and directional performance metrics."""

    actual_values = np.asarray(actual)
    predicted_values = np.asarray(predicted)

    return {
        "MAE": mean_absolute_error(
            actual_values,
            predicted_values,
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                actual_values,
                predicted_values,
            )
        ),
        "R2": r2_score(
            actual_values,
            predicted_values,
        ),
        "Directional_Accuracy": np.mean(
            np.sign(actual_values) == np.sign(predicted_values)
        ) * 100,
    }


def train_linear_regression(splits):
    """
    Train Linear Regression and evaluate on validation data.

    The test dataset is deliberately not used here.
    """

    model = build_linear_regression_model()

    model.fit(
        splits["X_train"],
        splits["y_train"],
    )

    predictions = model.predict(
        splits["X_validation"]
    )

    model_metrics = evaluate_regression(
        splits["y_validation"],
        predictions,
    )

    baseline_predictions = np.zeros(
        len(splits["y_validation"])
    )

    baseline_metrics = evaluate_regression(
        splits["y_validation"],
        baseline_predictions,
    )

    return model, {
        "linear_regression": model_metrics,
        "zero_return_baseline": baseline_metrics,
    }
