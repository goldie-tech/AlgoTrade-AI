from app.data.indicators import add_all_indicators
import pandas as pd

from app.data.corporate_actions import (
    get_corporate_actions,
    adjust_price_history,
    load_corporate_actions,
)
def add_ohlc_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add data quality flags without modifying raw OHLC values."""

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
    """Calculate daily percentage returns using adjusted prices when available."""

    df = df.copy()

    price_column = (
        "adjusted_close"
        if "adjusted_close" in df.columns
        else "close"
    )

    df["Daily_Return"] = df[price_column].pct_change() * 100

    return df


def add_previous_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add previous-session OHLCV information."""

    df = df.copy()

    price_columns = ["open", "high", "low", "close"]

    for column in price_columns:
        source_column = (
            f"adjusted_{column}"
            if f"adjusted_{column}" in df.columns
            else column
        )

        df[f"Previous_{column.capitalize()}"] = (
            df[source_column].shift(1)
        )

    df["Previous_Traded_quantity"] = (
        df["traded_quantity"].shift(1)
    )

    return df


def add_prediction_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create future price and percentage-return targets."""

    df = df.copy()

    price_column = (
        "adjusted_close"
        if "adjusted_close" in df.columns
        else "close"
    )

    current_price = df[price_column]

    next_price = current_price.shift(-1)
    five_session_price = current_price.shift(-5)

    # Future closing prices
    df["Target_Next_Day"] = next_price
    df["Target_5_Day"] = five_session_price

    # Future percentage returns
    df["Target_Next_Day_Return"] = (
        (next_price / current_price) - 1
    ) * 100

    df["Target_5_Day_Return"] = (
        (five_session_price / current_price) - 1
    ) * 100

    return df


def build_feature_dataset(df: pd.DataFrame, symbol=None, actions=None,
                          registry_path="data/reference/corporate_actions.csv",
                          allow_provisional=False) -> pd.DataFrame:
    """Build the complete feature dataset for machine learning. Adjusts FIRST, then features.

    Closes the single-stock trap: build_feature_dataset() used to use
    adjusted columns only if the caller had already created them.
    Now it adjusts first when a symbol (or explicit actions) is given.
    """

    if actions is None and symbol is not None:
        # Registry may not exist yet in a fresh checkout — then no
        # actions are applied, and the caller must know that.
        from pathlib import Path
        if Path(registry_path).exists():
            actions = load_corporate_actions(registry_path, symbol=symbol)
        else:
            actions = []
    if actions:
        # adjust_price_history() recomputes adjusted_* from RAW columns
        # every time, so calling it here is idempotent — it cannot
        # double-adjust. Raw columns are never touched.
        df = adjust_price_history(df, actions,
                                  allow_provisional=allow_provisional)

    df = df.copy()

    df = add_ohlc_quality_flags(df)
    df = add_all_indicators(df)
    df = add_daily_returns(df)
    df = add_previous_session_features(df)
    df = add_prediction_targets(df)

    return df

def build_multi_stock_dataset(
    stock_data: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Build a combined feature dataset with automatic corporate-action adjustments."""

    datasets = []

    for symbol, df in stock_data.items():

        df = df.copy()
        df = df.sort_values("published_date")

        actions = get_corporate_actions(symbol)

        if actions:
            df = adjust_price_history(df, actions)

        df = build_feature_dataset(df)
        df["symbol"] = symbol.upper()

        datasets.append(df)

    if not datasets:
        raise ValueError("No stock data provided.")

    return pd.concat(datasets, ignore_index=True)
