
"""
NEPSE index, sector and market-level data utilities.

Index data is handled separately from individual-stock data.
The source CSV is preserved; suspicious records are flagged, not deleted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


INDEX_DIR = Path("data/raw")
SECTOR_INDEX_DIR = Path("data/raw/index")
SECTOR_MAP_PATH = Path("data/reference/symbol_sector.csv")

INDEX_REQUIRED_COLUMNS = [
    "published_date",
    "open",
    "high",
    "low",
    "close",
]

# Backwards-compatible name: quantity and amount are optional for indices.
INDEX_COLUMNS = INDEX_REQUIRED_COLUMNS

SECTOR_MAP_COLUMNS = ["symbol", "sector", "sub_sector"]


def expected_index_path(index_symbol: str) -> Path:
    """Return the expected CSV path for an index symbol."""
    symbol = index_symbol.strip().upper()

    if symbol in {"NEPSE", "NEPSE_INDEX"}:
        return INDEX_DIR / "NEPSE_INDEX.csv"

    return SECTOR_INDEX_DIR / f"{symbol}.csv"


def load_index_history(
    index_symbol: str = "NEPSE",
    index_dir: Union[str, Path] = INDEX_DIR,
) -> pd.DataFrame:
    """
    Load index history and add quality flags.

    Required: published_date, open, high, low, close.
    Optional: per_change, traded_quantity, traded_amount, status.

    Does not drop rows, fill missing values, or modify the source CSV.
    Source per_change is retained for auditing, not used for returns.
    """
    symbol = index_symbol.strip().upper()
    directory = Path(index_dir)

    filename = (
        "NEPSE_INDEX.csv"
        if symbol in {"NEPSE", "NEPSE_INDEX"}
        else f"{symbol}.csv"
    )
    path = directory / filename

    if not path.exists():
        raise FileNotFoundError(
            f"No index data for {symbol}: {path}. "
            "Expected an index CSV with date and OHLC columns."
        )

    df = pd.read_csv(path)

    missing = [
        column
        for column in INDEX_REQUIRED_COLUMNS
        if column not in df.columns
    ]
    if missing:
        raise ValueError(
            f"{symbol} index file {path}: missing columns {missing}"
        )

    # Parse dates; fail loudly rather than silently losing records.
    parsed_dates = pd.to_datetime(
        df["published_date"],
        errors="coerce",
    )
    if parsed_dates.isna().any():
        bad_count = int(parsed_dates.isna().sum())
        raise ValueError(
            f"{path}: {bad_count} invalid published_date values"
        )

    df["published_date"] = parsed_dates

    # Convert available numeric fields. Missing quantity remains missing.
    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "per_change",
        "traded_quantity",
        "traded_amount",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    # Stable ordering; duplicate dates are preserved and flagged.
    df = (
        df.sort_values("published_date", kind="stable")
        .reset_index(drop=True)
    )

    df["duplicate_date"] = df["published_date"].duplicated(
        keep=False
    )

    prices = df[["open", "high", "low", "close"]]
    finite_prices = np.isfinite(prices).all(axis=1)
    positive_prices = (prices > 0).all(axis=1)

    # Strict OHLC validation is retained for quality reporting.
    df["index_ohlc_valid"] = (
        finite_prices
        & positive_prices
        & (df["high"] >= df["low"])
        & (df["open"] >= df["low"])
        & (df["open"] <= df["high"])
        & (df["close"] >= df["low"])
        & (df["close"] <= df["high"])
    )

    # A valid close-to-close return does not require a valid opening price.
    df["index_close_valid"] = (
        np.isfinite(df["close"])
        & (df["close"] > 0)
    )

    # Require a valid high-low-close range for both sessions.
    df["index_close_range_valid"] = (
        np.isfinite(df[["high", "low", "close"]]).all(axis=1)
        & (df[["high", "low", "close"]] > 0).all(axis=1)
        & (df["high"] >= df["low"])
        & (df["close"] >= df["low"])
        & (df["close"] <= df["high"])
    )

    previous_close = df["close"].shift(1)

    previous_close_range_valid = df[
        "index_close_range_valid"
    ].shift(1, fill_value=False)

    previous_date_unique = ~df["duplicate_date"].shift(
        1,
        fill_value=True,
    )

    return_valid = (
        df["index_close_range_valid"]
        & previous_close_range_valid
        & ~df["duplicate_date"]
        & previous_date_unique
    )

    df["index_return_valid"] = return_valid

    df["index_daily_return"] = np.where(
        return_valid,
        df["close"] / previous_close - 1,
        np.nan,
    )

    # Audit source per_change without treating it as authoritative.
    if "per_change" in df.columns:
        source_change = df["per_change"]
        df["per_change_difference"] = (
            source_change - df["index_daily_return"] * 100
        )
        df["per_change_mismatch"] = (
            df["index_return_valid"]
            & source_change.notna()
            & (df["per_change_difference"].abs() > 0.02)
        )

    return df


def load_symbol_sector_map(
    path: Union[str, Path] = SECTOR_MAP_PATH,
) -> dict[str, str]:
    """Load the manually verified symbol-to-sector mapping."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"No symbol->sector map: {path}. Create it with columns "
            f"{SECTOR_MAP_COLUMNS}. Do not invent sector assignments."
        )

    mapping = pd.read_csv(path, dtype=str).fillna("")
    missing = [
        column
        for column in SECTOR_MAP_COLUMNS
        if column not in mapping.columns
    ]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    return {
        row["symbol"].strip().upper(): row["sector"].strip()
        for _, row in mapping.iterrows()
        if row["symbol"].strip()
    }


def symbols_in_sector(
    sector: str,
    sector_map: dict[str, str],
) -> list[str]:
    """Return symbols belonging to a sector, case-insensitively."""
    wanted = sector.strip().lower()

    return sorted(
        symbol
        for symbol, mapped_sector in sector_map.items()
        if mapped_sector.strip().lower() == wanted
    )


def build_sector_index_dataset(
    sector: str,
    index_dir: Union[str, Path] = SECTOR_INDEX_DIR,
) -> pd.DataFrame:
    """Load a sector-index CSV without applying stock-data assumptions."""
    filename = sector.strip().upper().replace(" ", "_") + ".csv"
    path = Path(index_dir) / filename

    if not path.exists():
        raise FileNotFoundError(
            f"No sector-index data for {sector!r}: {path}"
        )

    df = pd.read_csv(path)

    missing = [
        column
        for column in INDEX_REQUIRED_COLUMNS
        if column not in df.columns
    ]
    if missing:
        raise ValueError(
            f"Sector index {path}: missing columns {missing}"
        )

    df["published_date"] = pd.to_datetime(
        df["published_date"],
        errors="raise",
    )

    return (
        df.sort_values("published_date", kind="stable")
        .reset_index(drop=True)
    )
