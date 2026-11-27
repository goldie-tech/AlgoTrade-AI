
from pathlib import Path
import re

import pandas as pd


BASE_URL = (
    "https://raw.githubusercontent.com/"
    "binayabaral/nepal-market-data/main/data/nepse"
)

REQUIRED_COLUMNS = [
    "published_date",
    "open",
    "high",
    "low",
    "close",
    "traded_quantity",
    "traded_amount",
]


def fetch_stock_history(symbol: str) -> pd.DataFrame:
    """
    Download and validate historical daily data for a NEPSE stock.
    """

    symbol = symbol.strip().upper()

    if not re.fullmatch(r"[A-Z0-9-]{1,20}", symbol):
        raise ValueError("Invalid NEPSE stock symbol.")

    url = f"{BASE_URL}/{symbol}.csv"

    try:
        df = pd.read_csv(url)
    except Exception as error:
        raise RuntimeError(
            f"Could not download data for {symbol}: {error}"
        ) from error

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    df["published_date"] = pd.to_datetime(
        df["published_date"],
        errors="coerce"
    )

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "traded_quantity",
        "traded_amount",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "published_date",
            "open",
            "high",
            "low",
            "close",
        ]
    )

    df = df.sort_values("published_date")

    df = df.drop_duplicates(
        subset=["published_date"],
        keep="last"
    )

    if df.empty:
        raise ValueError(
            f"No valid historical records found for {symbol}."
        )

    if (
        (df[["open", "high", "low", "close"]] <= 0)
        .any()
        .any()
    ):
        raise ValueError("Invalid non-positive stock prices found.")

    if (df["high"] < df["low"]).any():
        raise ValueError("Invalid OHLC data: high is below low.")

    return df.reset_index(drop=True)


def save_stock_history(df: pd.DataFrame, symbol: str) -> Path:
    """
    Save historical stock data to a local CSV file.
    """

    symbol = symbol.strip().upper()

    if not re.fullmatch(r"[A-Z0-9-]{1,20}", symbol):
        raise ValueError("Invalid NEPSE stock symbol.")

    project_root = Path(__file__).resolve().parents[3]

    output_dir = project_root / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    file_path = output_dir / f"{symbol}.csv"

    df.to_csv(file_path, index=False)

    return file_path


def load_stock_history(symbol: str) -> pd.DataFrame:
    """
    Load previously saved historical stock data.
    """

    symbol = symbol.strip().upper()

    if not re.fullmatch(r"[A-Z0-9-]{1,20}", symbol):
        raise ValueError("Invalid NEPSE stock symbol.")

    project_root = Path(__file__).resolve().parents[3]

    file_path = (
        project_root / "data" / "raw" / f"{symbol}.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"No saved historical data found for {symbol}."
        )

    return pd.read_csv(
        file_path,
        parse_dates=["published_date"]
    )
