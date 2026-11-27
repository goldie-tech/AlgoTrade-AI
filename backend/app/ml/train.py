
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

from app.data.nepse_csv import load_stock_history
from app.data.features import build_multi_stock_dataset
from app.ml.dataset import prepare_training_data


def load_training_dataset(
    symbols: list[str],
    target: str = "Target_Next_Day_Return",
):
    """
    Load stock histories and prepare chronological ML data.
    """

    stock_data = {
        symbol: load_stock_history(symbol)
        for symbol in symbols
    }

    feature_data = build_multi_stock_dataset(stock_data)

    X, y, metadata = prepare_training_data(
        feature_data,
        target=target,
        allowed_symbols=symbols,
    )

    return X, y, metadata


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    metadata: pd.DataFrame,
    gap_sessions: int = 1,
):
    """
    Split data chronologically into 70% train,
    15% validation, and 15% test.
    """

    if gap_sessions < 0:
        raise ValueError("gap_sessions cannot be negative.")

    if not (len(X) == len(y) == len(metadata)):
        raise ValueError("X, y, and metadata must have equal lengths.")

    if len(X) < 20:
        raise ValueError("Not enough records for chronological splitting.")

    unique_dates = sorted(metadata["published_date"].unique())

    if len(unique_dates) < 20:
        raise ValueError("Not enough unique dates for chronological splitting.")

    train_end = int(len(unique_dates) * 0.70)
    validation_end = int(len(unique_dates) * 0.85)

    train_dates = unique_dates[:max(0, train_end - gap_sessions)]
    validation_dates = unique_dates[
        train_end: max(train_end, validation_end - gap_sessions)
    ]
    test_dates = unique_dates[validation_end:]

    if not train_dates or not validation_dates or not test_dates:
        raise ValueError("Insufficient data after applying the split gap.")

    train_mask = metadata["published_date"].isin(train_dates)
    validation_mask = metadata["published_date"].isin(validation_dates)
    test_mask = metadata["published_date"].isin(test_dates)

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
    """
    Create a Linear Regression pipeline.

    Scaling is fitted only on training data.
    """

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])


def evaluate_regression(
    actual: pd.Series,
    predicted: np.ndarray,
):
    """
    Calculate regression and directional performance metrics.
    """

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
