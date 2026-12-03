"""Feature engineering for already-cleaned and corporate-action-adjusted data.

Corporate-action loading, adjustment, and validation belong exclusively
to app.data.pipeline. This module must never apply corporate actions.
"""

import pandas as pd

from app.data.indicators import add_all_indicators


def add_ohlc_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add OHLC quality flags without modifying raw OHLC values."""

    df = df.copy()

    df["ohlc_valid"] = (
        (df["high"] >= df[["open", "low", "close"]].max(axis=1))
        & (df["low"] <= df[["open", "high", "close"]].min(axis=1))
        & (df["high"] >= df["low"])
    )

    df["open_within_range"] = (
        (df["open"] >= df["low"])
        & (df["open"] <= df["high"])
    )

    df["open_reliable"] = (
        df["open_within_range"] & df["ohlc_valid"]
    )

    return df


def add_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily percentage returns from adjusted closing prices."""

    if "adjusted_close" not in df.columns:
        raise ValueError(
            "Feature engineering requires adjusted_close. "
            "Build the stock dataset through app.data.pipeline first."
        )

    df = df.copy()
    df["Daily_Return"] = df["adjusted_close"].pct_change() * 100

    return df


def add_previous_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add previous-session adjusted OHLC and previous traded quantity."""

    df = df.copy()

    for column in ["open", "high", "low", "close"]:
        adjusted_column = f"adjusted_{column}"

        if adjusted_column not in df.columns:
            raise ValueError(
                f"Missing {adjusted_column}. "
                "Build the stock dataset through the pipeline first."
            )

        df[f"Previous_{column.capitalize()}"] = (
            df[adjusted_column].shift(1)
        )

    df["Previous_Traded_quantity"] = (
        df["traded_quantity"].shift(1)
    )

    return df


def add_prediction_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create next-session and five-session targets and their endpoint dates."""

    df = df.copy()

    current_price = df["adjusted_close"]
    session_dates = pd.to_datetime(df["published_date"])

    next_price = current_price.shift(-1)
    five_session_price = current_price.shift(-5)

    # Future closing prices.
    df["Target_Next_Day"] = next_price
    df["Target_5_Day"] = five_session_price

    # Future percentage returns.
    df["Target_Next_Day_Return"] = (
        (next_price / current_price) - 1
    ) * 100

    df["Target_5_Day_Return"] = (
        (five_session_price / current_price) - 1
    ) * 100

    # Exact endpoint dates allow leakage-safe chronological splitting.
    df["Target_Next_Day_Date"] = session_dates.shift(-1)
    df["Target_5_Day_Date"] = session_dates.shift(-5)

    return df


def build_feature_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Build features for one pipeline-processed stock frame.

    This function does not load raw data or apply corporate actions.
    """

    required_columns = {
        "published_date",
        "open",
        "high",
        "low",
        "close",
        "traded_quantity",
        "adjusted_close",
        "ca_factor_applied",
    }

    missing = sorted(required_columns - set(df.columns))

    if missing:
        raise ValueError(
            "Feature builder requires pipeline-processed data. "
            f"Missing columns: {missing}"
        )

    df = (
        df.copy()
        .sort_values("published_date")
        .reset_index(drop=True)
    )

    df = add_ohlc_quality_flags(df)
    df = add_all_indicators(df)
    df = add_daily_returns(df)
    df = add_previous_session_features(df)
    df = add_prediction_targets(df)

    return df


def build_multi_stock_features(
    stock_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build and combine features from pipeline-processed stock frames."""

    datasets = []

    for symbol, stock_df in stock_data.items():
        df = build_feature_dataset(stock_df)
        df["symbol"] = symbol.strip().upper()
        datasets.append(df)

    if not datasets:
        raise ValueError("No stock data provided.")

    return pd.concat(datasets, ignore_index=True)


# Backward-compatible function name.
# Input must now be pipeline-processed data, not raw CSV histories.
def build_multi_stock_dataset(
    stock_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    return build_multi_stock_features(stock_data)
