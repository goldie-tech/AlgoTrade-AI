"""
Data-quality and missing-session validation for AlgoTrade-AI.

Calendar rule — read this first, it is the whole point of this file:
  NEPSE's trading week CHANGED. In 2011 the week was Sun-Thu
  (Fri/Sat absent). By Nov 2026 it is Mon-Fri (Sat/Sun absent),
  after the switch in April 2026. Festival closures are also long
  (e.g. 2026-10-16 -> 2026-10-26 for Dashain).

  So this module NEVER assumes one fixed weekday set, NEVER flags a
  long gap as "missing" on its own, and NEVER fills in sessions.
  It reports:
    * hard errors — duplicate dates, exact-duplicate OHLCV rows,
      high < low, close outside [low, high], non-positive prices.
      (Open outside [low, high] is NOT an error here — see
      check_ohlc(): in this source open is the previous close,
      i.e. a reference price, and it is outside the day's range
      on 555 of 3,538 NABIL rows. It is reported once as a warning.)
    * gaps — listed with their length in calendar days, classified
      only as short / long, for a human to check against the
      exchange calendar;
    * weekday distribution BY YEAR — so the Sun-Thu -> Mon-Fri
      shift is visible in the data instead of being assumed.

  An open != prev_close is only an error if it is NOT a verified
  ex-date. Pass the symbol's verified ex-dates in; provisional
  ex-dates are reported separately as "needs verification".
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Iterable, Optional

import pandas as pd

from .corporate_actions import CorporateAction


def _dates(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["published_date"]).dt.date


def check_ohlc(df: pd.DataFrame) -> list[dict]:
    """Hard OHLC errors. Every entry is a fact about the file, not a fix."""
    flags: list[dict] = []
    data = df.copy()
    data["published_date"] = pd.to_datetime(data["published_date"])
    data = data.sort_values("published_date").reset_index(drop=True)

    if data["published_date"].duplicated().any():
        for d in data.loc[data["published_date"].duplicated(),
                          "published_date"].dt.date.unique():
            flags.append({"type": "duplicate_date", "date": str(d),
                          "severity": "error"})
    dup = data.duplicated(
        subset=["open", "high", "low", "close", "traded_quantity"],
        keep=False)
    for _, row in data[dup].iterrows():
        flags.append({
            "type": "exact_duplicate_ohlcv_row",
            "date": str(pd.to_datetime(row["published_date"]).date()),
            "severity": "error",
            "note": "Identical OHLCV on a different date — check the source; "
                    "do not dedupe by value."})
    for _, row in data[data["high"] < data["low"]].iterrows():
        flags.append({"type": "high_below_low",
                      "date": str(pd.to_datetime(row["published_date"]).date()),
                      "severity": "error"})
    # Open outside [low, high] is NOT a hard error in this dataset:
    # the source fills open with the previous close (the reference
    # price), which is often outside today's range — 555 of 3,538
    # NABIL rows. Flagging those as errors would drown the real
    # errors. Report it once as a warning about the source instead.
    # Close outside [low, high] IS a hard error (close is a real trade).
    for _, row in data[
            (data["close"] < data["low"]) | (data["close"] > data["high"])].iterrows():
        flags.append({
            "type": "close_outside_high_low",
            "date": str(pd.to_datetime(row["published_date"]).date()),
            "severity": "error",
            "note": "Close outside its own day's [low, high] — bad data."})
    n_open_outside = int(
        ((data["open"] < data["low"]) | (data["open"] > data["high"])).sum())
    if n_open_outside:
        flags.append({
            "type": "open_is_reference_price",
            "date": "",
            "severity": "warning",
            "note": (f"Open is outside [low, high] on {n_open_outside} of "
                     f"{len(data)} sessions. In this source open is the "
                     "previous close (reference price), not a true first "
                     "trade — do not treat those rows as errors, and do "
                     "not use open as a true open price.")})
    for col in ("open", "high", "low", "close"):
        bad = data[data[col] <= 0]
        for _, row in bad.iterrows():
            flags.append({"type": f"non_positive_{col}",
                          "date": str(pd.to_datetime(row["published_date"]).date()),
                          "severity": "error"})
    return flags


def weekday_distribution_by_year(df: pd.DataFrame) -> dict[int, dict[str, int]]:
    """{year: {Mon: n, Tue: n, ...}} — shows the calendar shift in the data.

    Weekday names are Mon..Sun. Do not read a single year's pattern
    as the rule for all years.
    """
    data = df.copy()
    dates = pd.to_datetime(data["published_date"])
    out: dict[int, dict[str, int]] = {}
    for year, group in data.groupby(dates.dt.year):
        counts = Counter(pd.to_datetime(group["published_date"]).dt.day_name())
        out[int(year)] = {day: int(counts.get(day, 0))
                          for day in ("Monday", "Tuesday", "Wednesday",
                                      "Thursday", "Friday", "Saturday",
                                      "Sunday")}
    return out


def check_missing_sessions(
    df: pd.DataFrame, *, long_gap_days: int = 7
) -> list[dict]:
    """List gaps between consecutive sessions. Gaps are REPORTED, not judged.

    A gap is a calendar-day difference > 1 between two sessions.
    Classification is only about length:
      short_gap — 2-3 days (a normal weekend, in either calendar)
      long_gap  — > long_gap_days (festival closure, calendar change,
                  or a genuinely missing stretch — a human must check
                  against the NEPSE calendar; this code cannot tell
                  which one it is).
    No gap is ever filled in, and no session is ever invented.
    """
    data = df.copy()
    dates = sorted(pd.to_datetime(data["published_date"]).dt.date.unique())
    gaps: list[dict] = []
    for prev, cur in zip(dates, dates[1:]):
        delta = (cur - prev).days
        if delta <= 1:
            continue
        gaps.append({
            "from": str(prev),
            "to": str(cur),
            "calendar_days": delta,
            "kind": "long_gap" if delta > long_gap_days else "short_gap",
            "note": ("Likely festival closure or calendar change — "
                     "check against the NEPSE calendar; do not assume "
                     "missing sessions.")
                    if delta > long_gap_days else
                    "Normal weekend gap in either calendar.",
        })
    return gaps


def check_open_jumps(
    df: pd.DataFrame,
    *,
    verified_ex_dates: Optional[Iterable[date]] = None,
    provisional_ex_dates: Optional[Iterable[date]] = None,
    jump_threshold: float = 0.03,
) -> list[dict]:
    """open != prev_close, explained only by a VERIFIED ex-date.

    In this dataset open == prev close on almost every normal day,
    so a >3% deviation is a candidate. It is "explained" only if its
    date is in verified_ex_dates. A provisional ex-date is reported
    as provisional — it excuses nothing until verified.
    """
    verified = {d if isinstance(d, date) else pd.to_datetime(d).date()
                for d in (verified_ex_dates or [])}
    provisional = {d if isinstance(d, date) else pd.to_datetime(d).date()
                   for d in (provisional_ex_dates or [])}
    data = df.copy()
    data["published_date"] = pd.to_datetime(data["published_date"])
    data = data.sort_values("published_date").reset_index(drop=True)
    data["prev_close"] = data["close"].shift(1)
    data["open_ratio"] = data["open"] / data["prev_close"]
    out: list[dict] = []
    for _, row in data.dropna(subset=["prev_close"]).iterrows():
        ratio = float(row["open_ratio"])
        if abs(ratio - 1) <= jump_threshold:
            continue
        d = pd.to_datetime(row["published_date"]).date()
        if d in verified:
            status, note = "explained_verified_ex_date", \
                "Open jump on a verified ex-date — expected."
        elif d in provisional:
            status, note = "provisional_ex_date", \
                "Jump on a PROVISIONAL ex-date — verify the action " \
                "before treating this as explained."
        else:
            status, note = "unexplained_jump", \
                "Jump with no registered action — investigate, " \
                "never auto-adjust."
        out.append({
            "date": str(d), "open_ratio": round(ratio, 4),
            "prev_close": float(row["prev_close"]),
            "open": float(row["open"]), "close": float(row["close"]),
            "status": status, "note": note})
    return out


def validate_history(
    df: pd.DataFrame,
    symbol: str = "?",
    actions: Optional[list[CorporateAction]] = None,
    *,
    jump_threshold: float = 0.03,
    long_gap_days: int = 7,
) -> dict:
    """Combined Phase 1 validation report for one (adjusted) frame."""
    actions = actions or []
    verified = [a.ex_date for a in actions
                if a.status == "verified" and a.adjusts_price()]
    provisional = [a.ex_date for a in actions
                   if a.status != "verified" and a.adjusts_price()]
    ohlc_flags = check_ohlc(df)
    gaps = check_missing_sessions(df, long_gap_days=long_gap_days)
    return {
        "symbol": symbol,
        "n_sessions": int(len(df)),
        "first_session": str(_dates(df).min()) if len(df) else None,
        "last_session": str(_dates(df).max()) if len(df) else None,
        "ohlc_flags": ohlc_flags,
        "n_ohlc_errors": sum(1 for f in ohlc_flags
                             if f.get("severity") == "error"),
        "weekday_by_year": weekday_distribution_by_year(df),
        "gaps": gaps,
        "n_gaps": len(gaps),
        "n_long_gaps": sum(1 for g in gaps if g["kind"] == "long_gap"),
        "long_gaps": [g for g in gaps if g["kind"] == "long_gap"],
        "open_jumps": check_open_jumps(
            df, verified_ex_dates=verified,
            provisional_ex_dates=provisional,
            jump_threshold=jump_threshold),
    }
