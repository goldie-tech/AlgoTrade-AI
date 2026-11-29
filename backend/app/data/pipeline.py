"""
Reusable NEPSE pipeline — one flow for every stock, not just NABIL.

Order (Aayush's rule): load -> clean -> adjust (verified actions only)
-> validate -> features/ML. Never the other way round.

    build_stock_dataset("NABIL")
        load_stock_history()   # data/raw/NABIL.csv
        clean_history()        # coerce, drop bad rows, dedupe by date
        adjust_price_history() # verified corporate actions only, via registry
        validate_history()     # OHLC + gaps + CA-aware open-jump check
        -> (adjusted DataFrame, report dict)

    build_multi_stock_dataset(["NABIL", "NICA", ...])
        same flow per symbol; a missing file for one symbol is recorded
        in the report and does NOT crash the whole run.

Nothing in this module knows about a specific symbol's data. NABIL is
only ever passed in as an argument, as the test symbol. If a function
only works for NABIL, that is a bug — fix it, do not hard-code around it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd

from .corporate_actions import (
    CorporateAction,
    adjust_price_history,
    load_corporate_actions,
)
from .data_quality import validate_history

REQUIRED_COLUMNS = ["published_date", "open", "high", "low", "close",
                    "traded_quantity"]


def get_available_symbols(data_dir: Union[str, Path] = "data/raw") -> list[str]:
    """Symbols with a CSV in data/raw/ (stem, upper-cased, sorted)."""
    directory = Path(data_dir)
    if not directory.exists():
        return []
    return sorted(p.stem.upper() for p in directory.glob("*.csv"))


def load_stock_history(
    symbol: str, data_dir: Union[str, Path] = "data/raw"
) -> pd.DataFrame:
    """Read data/raw/{SYMBOL}.csv. Raises FileNotFoundError (clear path).

    Does NOT clean or adjust — that is clean_history() /
    adjust_price_history(). Callers that need a usable frame should use
    build_stock_dataset() instead.
    """
    symbol = symbol.strip().upper()
    path = Path(data_dir) / f"{symbol}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No data file for {symbol}: {path}. "
            "Add data/raw/{SYMBOL}.csv first — do not invent data.")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{symbol}: missing columns {missing} in {path}")
    df["published_date"] = pd.to_datetime(df["published_date"])
    return df.sort_values("published_date").reset_index(drop=True)


def clean_history(df: pd.DataFrame, symbol: str = "?") -> tuple[pd.DataFrame, dict]:
    """Coerce numerics, drop unusable rows, dedupe by date.

    Drops (and counts): NaN OHLC, non-positive prices, high < low.
    Exact-duplicate OHLCV rows on different dates are NOT dropped here
    — they are flagged by validate_history() for human review, because
    dropping them would hide a possible source error.
    Returns (cleaned_df, cleaning_report).
    """
    out = df.copy()
    n_in = len(out)
    for col in ["open", "high", "low", "close", "traded_quantity"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    dropped_nan = int(out[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    out = out.dropna(subset=["open", "high", "low", "close"])
    bad_price = int(((out[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())
    out = out[out[["open", "high", "low", "close"]].gt(0).all(axis=1)]
    bad_range = int((out["high"] < out["low"]).sum())
    out = out[out["high"] >= out["low"]]
    n_dup_dates = int(out["published_date"].duplicated().sum())
    out = out.drop_duplicates(subset=["published_date"], keep="first")
    out = out.sort_values("published_date").reset_index(drop=True)
    report = {
        "symbol": symbol,
        "rows_in": n_in,
        "rows_out": int(len(out)),
        "dropped_nan_ohlc": dropped_nan,
        "dropped_non_positive_price": bad_price,
        "dropped_high_below_low": bad_range,
        "dropped_duplicate_dates": n_dup_dates,
    }
    return out, report


def build_stock_dataset(
    symbol: str,
    data_dir: Union[str, Path] = "data/raw",
    registry_path: Union[str, Path] = "data/reference/corporate_actions.csv",
    *,
    allow_provisional: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Full Phase 1 flow for ONE symbol. Returns (df, report).

    df has raw columns untouched plus adjusted_open/high/low/close,
    adjusted_traded_quantity, is_ex_date, ca_factor_applied.
    report has cleaning, actions applied, validation and gap sections.
    Raises FileNotFoundError if the symbol CSV is missing, ValueError
    if a provisional action would be applied without the explicit flag.
    """
    symbol = symbol.strip().upper()
    raw = load_stock_history(symbol, data_dir=data_dir)
    cleaned, cleaning = clean_history(raw, symbol=symbol)

    actions: list[CorporateAction] = []
    registry_note = "no registry file — no actions applied"
    registry = Path(registry_path)
    if registry.exists():
        actions = load_corporate_actions(registry, symbol=symbol)
        registry_note = (f"{len(actions)} registered action(s) for {symbol} "
                         f"({sum(1 for a in actions if a.status == 'verified')} "
                         "verified)")
    adjusted = adjust_price_history(
        cleaned, actions, allow_provisional=allow_provisional)
    validation = validate_history(
        adjusted, symbol=symbol, actions=actions)
    report = {
        "symbol": symbol,
        "registry": registry_note,
        "actions_applied": [
            {"ex_date": str(a.ex_date), "action_type": a.action_type,
             "status": a.status}
            for a in actions if a.adjusts_price()],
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
    """Same flow for many symbols. One bad symbol never kills the run.

    Returns ({symbol: adjusted_df}, report) where report has per-symbol
    entries and a "failed" list with the error for each symbol that
    could not be built. Callers must check report["failed"] — an empty
    dict for a symbol is not the same as a successful build.
    """
    frames: dict[str, pd.DataFrame] = {}
    per_symbol: dict[str, dict] = {}
    failed: dict[str, str] = {}
    for symbol in symbols:
        symbol = symbol.strip().upper()
        try:
            df, report = build_stock_dataset(
                symbol, data_dir=data_dir, registry_path=registry_path,
                allow_provisional=allow_provisional)
        except Exception as exc:  # noqa: BLE001 — recorded, not swallowed
            failed[symbol] = f"{type(exc).__name__}: {exc}"
            continue
        frames[symbol] = df
        per_symbol[symbol] = report
    return frames, {"symbols": per_symbol, "failed": failed}


def build_market_breadth(
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Market breadth from already-built per-stock frames — no new data.

    Per trading date (union of all sessions): advancers (close up vs
    previous close for that symbol), decliners, unchanged, breadth =
    advancers - decliners, and total traded amount where available.
    A symbol contributes only on dates it actually traded.
    """
    rows = []
    for symbol, df in frames.items():
        d = df.sort_values("published_date").copy()
        d["prev_close"] = d["close"].shift(1)
        d["change"] = d["close"] - d["prev_close"]
        for _, r in d.dropna(subset=["prev_close"]).iterrows():
            rows.append({
                "published_date": pd.to_datetime(r["published_date"]),
                "symbol": symbol,
                "change": float(r["change"]),
                "traded_amount": (float(r["traded_amount"])
                                  if "traded_amount" in d.columns
                                  and pd.notna(r.get("traded_amount")) else None),
            })
    if not rows:
        return pd.DataFrame(columns=[
            "published_date", "advancers", "decliners", "unchanged",
            "breadth", "n_traded", "total_traded_amount"])
    long = pd.DataFrame(rows)
    out = []
    for date_, group in long.groupby("published_date"):
        adv = int((group["change"] > 0).sum())
        dec = int((group["change"] < 0).sum())
        unc = int((group["change"] == 0).sum())
        out.append({
            "published_date": date_,
            "advancers": adv,
            "decliners": dec,
            "unchanged": unc,
            "breadth": adv - dec,
            "n_traded": len(group),
            "total_traded_amount": group["traded_amount"].sum(min_count=1),
        })
    return pd.DataFrame(out).sort_values("published_date").reset_index(drop=True)
