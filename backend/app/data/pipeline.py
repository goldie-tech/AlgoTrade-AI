"""
Reusable NEPSE pipeline — one flow for every stock, not just NABIL.

Order: load -> clean -> adjust (verified actions only)
-> validate -> features/ML. Never the other way round.

build_stock_dataset("NABIL")
    load_stock_history()
    clean_history()
    adjust_price_history()
    validate_history()

build_multi_stock_dataset(["NABIL", "NICA", ...])
    Same flow per symbol. A missing or invalid symbol is recorded
    in the report without stopping the other symbols.

Raw source files are never modified.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Iterable, Union

import pandas as pd

from pathlib import Path
from typing import Iterable, Union

import pandas as pd

from .corporate_actions import (
    CorporateAction,
    adjust_price_history,
    load_corporate_actions,
)
from .data_quality import validate_history


REQUIRED_COLUMNS = [
    "published_date",
    "open",
    "high",
    "low",
    "close",
    "traded_quantity",
]


def get_available_symbols(
    data_dir: Union[str, Path] = "data/raw",
) -> list[str]:
    """Return available stock symbols, excluding market indices."""
    directory = Path(data_dir)

    if not directory.exists():
        return []

    reserved_names = {"NEPSE", "NEPSE_INDEX"}

    return sorted(
        path.stem.upper()
        for path in directory.glob("*.csv")
        if path.stem.upper() not in reserved_names
    )


def load_stock_history(
    symbol: str,
    data_dir: Union[str, Path] = "data/raw",
) -> pd.DataFrame:
    """Load raw stock history without cleaning or adjusting."""
    symbol = symbol.strip().upper()
    path = Path(data_dir) / f"{symbol}.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"No data file for {symbol}: {path}. "
            "Add data/raw/{SYMBOL}.csv first — do not invent data."
        )

    df = pd.read_csv(path)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{symbol}: missing columns {missing} in {path}"
        )

    df["published_date"] = pd.to_datetime(
        df["published_date"],
        errors="coerce",
    )

    return (
        df.sort_values("published_date")
        .reset_index(drop=True)
    )



def clean_history(
    df: pd.DataFrame,
    symbol: str = "?",
) -> tuple[pd.DataFrame, dict]:
    """
    Clean stock history and report invalid or duplicate rows.

    Exact duplicate OHLCV records are collapsed.
    Conflicting duplicate dates are rejected.
    Missing or non-finite quantities are retained as NaN.
    Raw source files are never modified.
    """
    out = df.copy()
    n_in = len(out)

    out["published_date"] = pd.to_datetime(
        out["published_date"],
        errors="coerce",
    )

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "traded_quantity",
    ]

    for column in numeric_columns:
        out[column] = pd.to_numeric(
            out[column],
            errors="coerce",
        )

    # Optional traded amount: normalize it if supplied.
    if "traded_amount" in out.columns:
        out["traded_amount"] = pd.to_numeric(
            out["traded_amount"],
            errors="coerce",
        )

        finite_amount = (
            out["traded_amount"].isna()
            | np.isfinite(out["traded_amount"])
        )
        out.loc[~finite_amount, "traded_amount"] = float("nan")

    # Missing quantity is allowed; infinity is not.
    quantity_finite = (
        out["traded_quantity"].isna()
        | np.isfinite(out["traded_quantity"])
    )

    non_finite_quantity = int(
        (~quantity_finite).sum()
    )

    out.loc[
        ~quantity_finite,
        "traded_quantity",
    ] = float("nan")

    missing_quantity = int(
        out["traded_quantity"].isna().sum()
    )

    invalid_dates = int(
        out["published_date"].isna().sum()
    )

    out = out.dropna(
        subset=["published_date"]
    )

    price_columns = [
        "open",
        "high",
        "low",
        "close",
    ]

    missing_prices = int(
        out[price_columns].isna().any(axis=1).sum()
    )

    out = out.dropna(
        subset=price_columns
    )

    finite_prices = pd.Series(
        True,
        index=out.index,
    )

    for column in price_columns:
        finite_prices &= np.isfinite(out[column])

    non_finite_prices = int(
        (~finite_prices).sum()
    )

    out = out.loc[finite_prices].copy()

    positive_prices = (
        out[price_columns] > 0
    ).all(axis=1)

    bad_price = int(
        (~positive_prices).sum()
    )

    out = out.loc[positive_prices].copy()

    valid_range = (
        out["high"] >= out["low"]
    )

    bad_range = int(
        (~valid_range).sum()
    )

    out = out.loc[valid_range].copy()

    # Compare OHLCV values for duplicate trading dates.
    duplicate_mask = out[
        "published_date"
    ].duplicated(keep=False)

    duplicate_rows = out.loc[duplicate_mask]

    conflicting_dates = []

    if not duplicate_rows.empty:
        for date_, group in duplicate_rows.groupby(
            "published_date"
        ):
            if len(
                group[numeric_columns].drop_duplicates()
            ) > 1:
                conflicting_dates.append(
                    str(date_.date())
                )

    if conflicting_dates:
        raise ValueError(
            f"{symbol}: conflicting duplicate trading dates: "
            f"{conflicting_dates[:10]}. "
            "Review the source data before training."
        )

    n_dup_dates = int(
        out["published_date"].duplicated().sum()
    )

    out = out.drop_duplicates(
        subset=["published_date"],
        keep="first",
    )

    out = (
        out.sort_values("published_date")
        .reset_index(drop=True)
    )

    report = {
        "symbol": symbol,
        "rows_in": n_in,
        "rows_out": int(len(out)),
        "dropped_invalid_dates": invalid_dates,
        "dropped_nan_ohlc": missing_prices,
        "dropped_non_finite_price": non_finite_prices,
        "dropped_non_positive_price": bad_price,
        "dropped_high_below_low": bad_range,
        "dropped_duplicate_dates": n_dup_dates,
        "missing_traded_quantity": missing_quantity,
        "non_finite_traded_quantity": non_finite_quantity,
    }

    return out, report

def build_stock_dataset(
    symbol: str,
    data_dir: Union[str, Path] = "data/raw",
    registry_path: Union[str, Path] = "data/reference/corporate_actions.csv",
    *,
    allow_provisional: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Build the complete dataset for one stock.

    Only verified corporate actions are applied by default.
    Provisional actions require explicit experimental opt-in.
    Raw OHLCV columns remain unchanged.
    """
    symbol = symbol.strip().upper()

    # 1. Load raw history.
    raw = load_stock_history(
        symbol,
        data_dir=data_dir,
    )

    # 2. Clean raw history.
    cleaned, cleaning = clean_history(
        raw,
        symbol=symbol,
    )

    # 3. Load the complete corporate-action registry.
    actions: list[CorporateAction] = []

    registry_note = (
        "no registry file — no corporate actions loaded"
    )

    registry = Path(registry_path)

    if registry.exists():
        actions = load_corporate_actions(
            registry,
            symbol=symbol,
        )

        verified_count = sum(
            action.status == "verified"
            for action in actions
        )

        provisional_count = sum(
            action.status == "provisional"
            for action in actions
        )

        registry_note = (
            f"{len(actions)} registered action(s) for {symbol}; "
            f"{verified_count} verified; "
            f"{provisional_count} provisional"
        )

    # 4. Separate verified and provisional actions.
    verified_actions = [
        action
        for action in actions
        if action.status == "verified"
    ]

    provisional_actions = [
        action
        for action in actions
        if action.status == "provisional"
    ]

    # 5. Select actions to apply.
    actions_to_apply = (
        actions
        if allow_provisional
        else verified_actions
    )

    # 6. Adjust prices and quantities.
    adjusted = adjust_price_history(
        cleaned,
        actions_to_apply,
        allow_provisional=allow_provisional,
    )

    # 7. Validate against the complete registry.
    validation = validate_history(
        adjusted,
        symbol=symbol,
        actions=actions,
    )

    # 8. Build transparent reporting.
    report = {
        "symbol": symbol,
        "registry": registry_note,
        "actions_applied": [
            {
                "ex_date": str(action.ex_date),
                "action_type": action.action_type,
                "status": action.status,
            }
            for action in actions_to_apply
            if action.adjusts_price()
        ],
        "provisional_actions_not_applied": [
            {
                "ex_date": str(action.ex_date),
                "action_type": action.action_type,
                "status": action.status,
                "notes": action.notes,
            }
            for action in provisional_actions
            if action not in actions_to_apply
        ],
        "cleaning": cleaning,
        "validation": validation,
    }

    return adjusted, report


def build_multi_stock_dataset(
    symbols: Iterable[str],
    data_dir: Union[str, Path] = "data/raw",
    registry_path: Union[str, Path] = "data/reference/corporate_actions.csv",
    *,
    allow_provisional: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """
    Build datasets for multiple symbols.

    A failure for one symbol does not stop the other symbols.
    Callers must inspect report["failed"].
    """
    frames: dict[str, pd.DataFrame] = {}
    per_symbol: dict[str, dict] = {}
    failed: dict[str, str] = {}

    for symbol in symbols:
        symbol = symbol.strip().upper()

        try:
            df, report = build_stock_dataset(
                symbol,
                data_dir=data_dir,
                registry_path=registry_path,
                allow_provisional=allow_provisional,
            )

        except Exception as exc:  # noqa: BLE001
            failed[symbol] = (
                f"{type(exc).__name__}: {exc}"
            )
            continue

        frames[symbol] = df
        per_symbol[symbol] = report

    return frames, {
        "symbols": per_symbol,
        "failed": failed,
    }


def build_market_breadth(
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Calculate market breadth from valid consecutive stock closes.

    Adjusted prices are preferred to avoid artificial movements
    caused by corporate actions.
    """
    rows = []

    for symbol, df in frames.items():
        d = (
            df.sort_values("published_date")
            .copy()
        )

        price_column = (
            "adjusted_close"
            if "adjusted_close" in d.columns
            else "close"
        )

        d[price_column] = pd.to_numeric(
            d[price_column],
            errors="coerce",
        )

        d["prev_close"] = d[price_column].shift(1)

        current_valid = (
            d[price_column].notna()
            & d[price_column].gt(0)
            & d[price_column].ne(float("inf"))
            & d[price_column].ne(float("-inf"))
        )

        previous_valid = (
            d["prev_close"].notna()
            & d["prev_close"].gt(0)
            & d["prev_close"].ne(float("inf"))
            & d["prev_close"].ne(float("-inf"))
        )

        valid = (
            current_valid
            & previous_valid
        )

        d.loc[valid, "change"] = (
            d.loc[valid, price_column]
            - d.loc[valid, "prev_close"]
        )

        for _, row in d.loc[valid].iterrows():
            traded_amount = None

            if (
                "traded_amount" in d.columns
                and pd.notna(row.get("traded_amount"))
            ):
                amount = float(
                    row["traded_amount"]
                )

                if (
                    pd.notna(amount)
                    and amount != float("inf")
                    and amount != float("-inf")
                ):
                    traded_amount = amount

            rows.append({
                "published_date": pd.to_datetime(
                    row["published_date"]
                ),
                "symbol": symbol,
                "change": float(row["change"]),
                "traded_amount": traded_amount,
            })

    output_columns = [
        "published_date",
        "advancers",
        "decliners",
        "unchanged",
        "breadth",
        "n_traded",
        "total_traded_amount",
    ]

    if not rows:
        return pd.DataFrame(
            columns=output_columns
        )

    long = pd.DataFrame(rows)
    out = []

    for date_, group in long.groupby(
        "published_date"
    ):
        adv = int(
            (group["change"] > 0).sum()
        )

        dec = int(
            (group["change"] < 0).sum()
        )

        unc = int(
            (group["change"] == 0).sum()
        )

        out.append({
            "published_date": date_,
            "advancers": adv,
            "decliners": dec,
            "unchanged": unc,
            "breadth": adv - dec,
            "n_traded": len(group),
            "total_traded_amount": (
                group["traded_amount"].sum(
                    min_count=1
                )
            ),
        })

    return (
        pd.DataFrame(
            out,
            columns=output_columns,
        )
        .sort_values("published_date")
        .reset_index(drop=True)
    )
