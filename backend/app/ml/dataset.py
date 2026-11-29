
import pandas as pd


TARGET_COLUMNS = [
    "Target_Next_Day_Return",
    "Target_5_Day_Return",
]


def prepare_training_data(
    df: pd.DataFrame,
    target: str = "Target_Next_Day_Return",
    allowed_symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Prepare historical stock data for machine learning.

    Preserves chronological order and returns stock/date metadata.
    Optionally restricts training data to selected stock symbols.
    """

    # Training guard (data accuracy first): refuse to train on raw
    # prices. One unadjusted bonus injects a fake return into
    # training. Callers must run adjust_price_history() first
    # (via build_feature_dataset() / build_multi_stock_dataset()).
    if "adjusted_close" not in df.columns:
        raise ValueError(
            "prepare_training_data() refuses to train: no adjusted_close "
            "column. Run adjust_price_history() first (via "
            "build_feature_dataset() / build_stock_dataset()). Training "
            "on raw prices would learn corporate-action jumps as real moves.")
    if "ca_factor_applied" not in df.columns:
        raise ValueError(
            "prepare_training_data() refuses to train: no ca_factor_applied "
            "column — adjustment was not run.")

    if target not in TARGET_COLUMNS:
        raise ValueError(f"Unsupported target: {target}")

    df = df.copy()

    required_columns = [
        "symbol",
        "published_date",
        "ohlc_valid",
        "open_reliable",
        target,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["published_date"] = pd.to_datetime(
        df["published_date"]
    )

    df["symbol"] = df["symbol"].str.upper()

    df = df.sort_values(
        ["symbol", "published_date"]
    ).copy()

    if allowed_symbols is not None:
        allowed_symbols = [
            symbol.strip().upper()
            for symbol in allowed_symbols
        ]

        df = df[
            df["symbol"].isin(allowed_symbols)
        ].copy()

    feature_columns = [
        "Daily_Return",
        "Previous_Close",
        "Previous_Traded_quantity",
        "SMA_20",
        "SMA_50",
        "RSI_14",
        "MACD",
        "MACD_Signal",
        "MACD_Histogram",
        "ATR_14",
        "Volume_SMA_20",
        "Volume_Ratio",
    ]

    missing_features = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    X = df[feature_columns].copy()
    y = df[target].copy()

    valid_rows = (
        X.notna().all(axis=1)
        & y.notna()
    )

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    metadata = df.loc[
        valid_rows,
        ["symbol", "published_date"]
    ].copy()

    return X, y, metadata
