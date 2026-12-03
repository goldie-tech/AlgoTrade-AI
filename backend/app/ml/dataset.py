import pandas as pd


TARGET_COLUMNS = [
    "Target_Next_Day_Return",
    "Target_5_Day_Return",
]

TARGET_DATE_COLUMNS = {
    "Target_Next_Day_Return": "Target_Next_Day_Date",
    "Target_5_Day_Return": "Target_5_Day_Date",
}


def prepare_training_data(
    df: pd.DataFrame,
    target: str = "Target_Next_Day_Return",
    allowed_symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Prepare features, target values, and leakage-control metadata."""

    if "adjusted_close" not in df.columns:
        raise ValueError(
            "Training requires adjusted_close. "
            "Build data through app.data.pipeline first."
        )

    if "ca_factor_applied" not in df.columns:
        raise ValueError(
            "Training requires ca_factor_applied. "
            "Corporate-action adjustment has not been confirmed."
        )

    if target not in TARGET_COLUMNS:
        raise ValueError(f"Unsupported target: {target}")

    target_date_column = TARGET_DATE_COLUMNS[target]

    required_columns = [
        "symbol",
        "published_date",
        "ohlc_valid",
        "open_reliable",
        target,
        target_date_column,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.copy()

    df["published_date"] = pd.to_datetime(
        df["published_date"],
        errors="raise",
    )

    df["target_date"] = pd.to_datetime(
        df[target_date_column],
        errors="coerce",
    )

    df["symbol"] = df["symbol"].str.strip().str.upper()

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
        & df["target_date"].notna()
    )

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    metadata = df.loc[
        valid_rows,
        ["symbol", "published_date", "target_date"],
    ].copy()

    return X, y, metadata
