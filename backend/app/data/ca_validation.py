"""
Corporate-action detection + validation for AlgoTrade-AI (NEPSE).

This module DETECTS and VALIDATES. It never adjusts a price.
Adjustment lives in corporate_actions.adjust_price_history() and only
happens for a registered, verified action.

Why detection alone is never enough, in this dataset:
  open is (almost always) equal to the previous close — the source
  fills open with the reference price. So any session where
  open / prev_close deviates by more than ~3% is a *candidate*, not
  a conclusion. It could be:
    * a corporate action (open ratio ~= the action's price factor,
      close stays near open, gap does not revert next day), or
    * a real market move (gap within the +/-10% circuit, no matching
      registered action), or
    * bad data (open outside its own day's [low, high], an exact
      duplicate row, or a gap that fully reverses the same day —
      e.g. NABIL 2026-10-29: open 518 vs prev close 545, close 552).

Rule: adjust only when a candidate matches a registered action
(same ex-date AND factor within tolerance). Everything else goes
into the "unexplained jumps" report for a human to check.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from .corporate_actions import CorporateAction, load_corporate_actions

DEFAULT_JUMP_THRESHOLD = 0.03   # |open/prev_close - 1| > 3% = candidate
DEFAULT_TOLERANCE = 0.01        # predicted factor vs observed, within 1%


# -- detection ------------------------------------------------------------
def detect_candidate_ex_dates(
    df: pd.DataFrame, *, jump_threshold: float = DEFAULT_JUMP_THRESHOLD
) -> pd.DataFrame:
    """Sessions where open deviates from the previous close.

    Returns a copy with prev_close, open_ratio, close_ratio,
    volume_ratio and intraday_range_pct. Empty on the first row
    (no previous close). A candidate is a flag for investigation,
    never a reason to adjust.
    """
    if "published_date" not in df.columns or "open" not in df.columns \
            or "close" not in df.columns:
        raise ValueError("detect_candidate_ex_dates needs published_date, "
                         "open and close columns")
    out = df.copy()
    out["published_date"] = pd.to_datetime(out["published_date"])
    out = out.sort_values("published_date").reset_index(drop=True)
    out["prev_close"] = out["close"].shift(1)
    out["open_ratio"] = out["open"] / out["prev_close"]
    out["close_ratio"] = out["close"] / out["prev_close"]
    if "traded_quantity" in out.columns:
        out["volume_ratio"] = (
            out["traded_quantity"] / out["traded_quantity"].shift(1))
    else:
        out["volume_ratio"] = float("nan")
    out["intraday_range_pct"] = (
        (out["high"] - out["low"]) / out["prev_close"]
        if "high" in out.columns and "low" in out.columns
        else float("nan"))
    candidates = out[
        (out["open_ratio"] - 1).abs() > jump_threshold
    ].copy()
    return candidates


# -- validation of one registered action ----------------------------------
def validate_action(
    df: pd.DataFrame,
    action: CorporateAction,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict:
    """Compare a registered action's predicted factor with the data.

    Verdicts:
      PASS               — ex-date is a session, factor matches open ratio
                           within tolerance.
      FAIL               — ex-date is a session, factor does NOT match.
                           Do not apply this action as registered.
      NO_DATA            — ex-date is not a trading session in this file.
                           Usually the ex-date is wrong (e.g. a book-
                           closure date was used instead).
      CASH_NO_ADJUSTMENT — cash dividend: factor 1.0 by definition.
                           The open ratio is NOT expected to match 1.0;
                           any gap that day is a real market move.
      NO_PREV_CLOSE      — ex-date is the first session in the file.
    """
    base = {
        "symbol": action.symbol,
        "action_type": action.action_type,
        "book_closure_date": str(action.book_closure_date),
        "ex_date": str(action.ex_date),
        "status": action.status,
        "source": action.source,
    }
    if not action.adjusts_price():
        return {**base, "predicted_factor": 1.0, "observed_open_ratio": None,
                "diff": None,
                "verdict": "CASH_NO_ADJUSTMENT",
                "note": "Cash dividend: no price adjustment expected."}

    data = df.copy()
    data["published_date"] = pd.to_datetime(data["published_date"])
    data = data.sort_values("published_date").reset_index(drop=True)
    ex_mask = data["published_date"].dt.date == action.ex_date
    if not ex_mask.any():
        return {**base, "predicted_factor": None,
                "observed_open_ratio": None, "diff": None,
                "verdict": "NO_DATA",
                "note": "Ex-date is not a trading session in this file. "
                        "Correct it to the first trading session after "
                        "book closure."}
    ex_idx = int(data.index[ex_mask][0])
    if ex_idx == 0:
        return {**base, "predicted_factor": None,
                "observed_open_ratio": None, "diff": None,
                "verdict": "NO_PREV_CLOSE",
                "note": "Ex-date is the first session in the file."}
    price_before = float(data.loc[ex_idx - 1, "close"])
    predicted = action.price_factor(price_before)
    observed = float(data.loc[ex_idx, "open"]) / price_before
    diff = observed - predicted
    verdict = "PASS" if abs(diff) <= tolerance else "FAIL"
    return {**base, "predicted_factor": round(predicted, 6),
            "observed_open_ratio": round(observed, 6),
            "diff": round(diff, 6), "verdict": verdict,
            "note": ("Factor matches the observed ex-date open."
                     if verdict == "PASS" else
                     "Factor does NOT match the observed open — "
                     "do not apply this action as registered. "
                     "Check the bonus/right parameters and the ex-date.")}


# -- whole-symbol report ----------------------------------------------------
def build_validation_report(
    df: pd.DataFrame,
    actions: list[CorporateAction],
    *,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict:
    """Per-action verdicts + unexplained jumps + data-quality flags.

    Unexplained = a candidate jump whose date matches NO registered
    action (or matches one but the factor is outside tolerance).
    Those rows are listed for human review and are never adjusted.
    """
    symbol = actions[0].symbol if actions else "?"
    data = df.copy()
    data["published_date"] = pd.to_datetime(data["published_date"])
    data = data.sort_values("published_date").reset_index(drop=True)

    results = [validate_action(data, a, tolerance=tolerance) for a in actions]
    matched_ex_dates = {
        r["ex_date"] for r in results if r["verdict"] in ("PASS", "FAIL")
    }

    candidates = detect_candidate_ex_dates(
        data, jump_threshold=jump_threshold)
    unexplained: list[dict] = []
    for _, row in candidates.iterrows():
        d = str(pd.to_datetime(row["published_date"]).date())
        if d in matched_ex_dates:
            continue
        unexplained.append({
            "published_date": d,
            "prev_close": float(row["prev_close"]),
            "open": float(row["open"]),
            "close": float(row["close"]),
            "open_ratio": round(float(row["open_ratio"]), 4),
            "close_ratio": round(float(row["close_ratio"]), 4),
            "volume_ratio": (round(float(row["volume_ratio"]), 2)
                             if pd.notna(row.get("volume_ratio")) else None),
            "note": "Jump with no matching registered action — "
                    "investigate, never auto-adjust.",
        })

    # Data-quality flags (report only — never auto-fix the data).
    flags: list[dict] = []
    if data["published_date"].duplicated().any():
        for d in data.loc[data["published_date"].duplicated(),
                          "published_date"].dt.date.unique():
            flags.append({"type": "duplicate_date", "date": str(d)})
    dup_ohlcv = data.duplicated(
        subset=["open", "high", "low", "close", "traded_quantity"],
        keep=False)
    for _, row in data[dup_ohlcv].iterrows():
        flags.append({
            "type": "exact_duplicate_ohlcv_row",
            "date": str(pd.to_datetime(row["published_date"]).date()),
            "note": "Identical OHLCV on a different date — check the source."})
    bad_ohlc = data[data["high"] < data["low"]]
    for _, row in bad_ohlc.iterrows():
        flags.append({"type": "high_below_low",
                      "date": str(pd.to_datetime(row["published_date"]).date())})
    outside = data[(data["open"] < data["low"]) | (data["open"] > data["high"])]
    for _, row in outside.iterrows():
        flags.append({
            "type": "open_outside_high_low",
            "date": str(pd.to_datetime(row["published_date"]).date()),
            "note": "Open outside its own day's [low, high] — likely bad data."})

    verdict_counts = {}
    for r in results:
        verdict_counts[r["verdict"]] = verdict_counts.get(r["verdict"], 0) + 1

    return {
        "symbol": symbol,
        "n_sessions": int(len(data)),
        "first_session": str(data["published_date"].dt.date.min()),
        "last_session": str(data["published_date"].dt.date.max()),
        "jump_threshold": jump_threshold,
        "tolerance": tolerance,
        "actions": results,
        "verdict_counts": verdict_counts,
        "n_candidates": int(len(candidates)),
        "unexplained_jumps": unexplained,
        "data_quality_flags": flags,
    }


def report_to_text(report: dict) -> str:
    """Human-readable version of build_validation_report()."""
    lines = [
        f"Corporate-action validation — {report['symbol']}",
        f"Sessions: {report['n_sessions']} "
        f"({report['first_session']} to {report['last_session']})",
        f"Verdicts: {report['verdict_counts']}",
        f"Candidate jumps (>{report['jump_threshold']:.0%}): "
        f"{report['n_candidates']}, unexplained: "
        f"{len(report['unexplained_jumps'])}",
        "",
        "Actions:",
    ]
    for r in report["actions"]:
        lines.append(
            f"  [{r['verdict']}] {r['ex_date']} {r['action_type']} "
            f"({r['status']}) predicted={r.get('predicted_factor')} "
            f"observed={r.get('observed_open_ratio')} — {r['note']}")
    if report["unexplained_jumps"]:
        lines.append("")
        lines.append("Unexplained jumps (investigate, never auto-adjust):")
        for u in report["unexplained_jumps"]:
            lines.append(
                f"  {u['published_date']} open_ratio={u['open_ratio']} "
                f"close_ratio={u['close_ratio']} "
                f"prev_close={u['prev_close']} open={u['open']} "
                f"close={u['close']}")
    if report["data_quality_flags"]:
        lines.append("")
        lines.append("Data-quality flags:")
        for f in report["data_quality_flags"]:
            lines.append(f"  {f['type']} {f.get('date', '')} "
                         f"{f.get('note', '')}".rstrip())
    return "\n".join(lines) + "\n"


# -- CLI ----------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    """python -m app.data.ca_validation --symbol NABIL

    Reads data/raw/{SYMBOL}.csv and data/reference/corporate_actions.csv
    (paths relative to the repo root, overridable with --data-dir /
    --registry). Prints the text report; with --json prints JSON.
    Exit 0 if every price-adjusting action PASSes or is cash-only,
    1 if any FAIL / NO_DATA / unexplained jump exists.
    """
    parser = argparse.ArgumentParser(
        description="Validate corporate actions against price history. "
                    "Detection only — this never adjusts a price.")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--registry",
                        default="data/reference/corporate_actions.csv")
    parser.add_argument("--threshold", type=float,
                        default=DEFAULT_JUMP_THRESHOLD)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    csv_path = Path(args.data_dir) / f"{args.symbol.upper()}.csv"
    if not csv_path.exists():
        print(f"ERROR: no data file for {args.symbol}: {csv_path}",
              file=sys.stderr)
        return 1
    df = pd.read_csv(csv_path)
    actions = load_corporate_actions(args.registry, symbol=args.symbol)
    report = build_validation_report(
        df, actions, jump_threshold=args.threshold,
        tolerance=args.tolerance)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(report_to_text(report))
    bad = report["verdict_counts"].get("FAIL", 0) \
        + report["verdict_counts"].get("NO_DATA", 0)
    return 1 if (bad or report["unexplained_jumps"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
