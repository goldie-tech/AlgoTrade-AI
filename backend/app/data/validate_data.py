"""
Data validation CLI — replaces the old print-only script.

Old behaviour (do NOT restore it):
  * top-level code that ran on import;
  * hard-coded ["NABIL", "NICA"];
  * crashed with FileNotFoundError because data/raw/NICA.csv
    does not exist in the repo.

New behaviour:
  * `python -m app.data.validate_data --symbols NABIL`
    (run from backend/; or --symbols NABIL NICA ... for many)
  * a missing CSV is reported as a failure for that symbol and the
    run continues with the other symbols — it never crashes the run;
  * open != prev_close is only "explained" on a VERIFIED ex-date.
    A provisional ex-date is reported as provisional, and any other
    jump is "unexplained" — investigate, never auto-adjust;
  * exit code 0 = all checked symbols clean, 1 = any failure
    (missing file, OHLC error, unexplained jump, FAIL verdict).

This is Phase 1 validation only. It does not train, backtest,
paper-trade or build a dashboard.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from .corporate_actions import load_corporate_actions
from .ca_validation import build_validation_report
from .data_quality import validate_history
from .pipeline import build_stock_dataset, clean_history, load_stock_history


def validate_symbol(
    symbol: str,
    data_dir: str = "data/raw",
    registry_path: str = "data/reference/corporate_actions.csv",
    *,
    allow_provisional: bool = False,
) -> dict:
    """Validate one symbol. Never raises for a missing CSV.

    Returns a report dict with "ok" (bool), "symbol", and either a
    "validation" section or an "error" string. Callers check "ok".
    """
    symbol = symbol.strip().upper()
    csv_path = Path(data_dir) / f"{symbol}.csv"
    if not csv_path.exists():
        return {"symbol": symbol, "ok": False,
                "error": f"No data file: {csv_path}"}
    try:
        _df, report = build_stock_dataset(
            symbol, data_dir=data_dir, registry_path=registry_path,
            allow_provisional=allow_provisional)
    except Exception as exc:  # noqa: BLE001 — diagnostic report, not a crash
        # Adjustment failed (e.g. a provisional action, or an ex-date
        # that is not a trading session). That is exactly what this
        # CLI is meant to report — so fall back to validating the
        # CLEANED, UNADJUSTED frame and return the full diagnostic,
        # instead of hiding it behind a one-line error. The symbol
        # is still FAIL, and nothing is adjusted here.
        try:
            raw = load_stock_history(symbol, data_dir=data_dir)
            cleaned, cleaning = clean_history(raw, symbol=symbol)
            actions = []
            registry = Path(registry_path)
            if registry.exists():
                actions = load_corporate_actions(registry, symbol=symbol)
            validation = validate_history(cleaned, symbol=symbol,
                                          actions=actions)
            ca_report = build_validation_report(cleaned, actions)
            unexplained = [j for j in validation["open_jumps"]
                           if j["status"] == "unexplained_jump"]
            return {"symbol": symbol, "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "report": {"symbol": symbol, "cleaning": cleaning,
                               "validation": validation,
                               "ca_validation": ca_report},
                    "unexplained_jumps": unexplained}
        except Exception as exc2:  # noqa: BLE001 — last resort
            return {"symbol": symbol, "ok": False,
                    "error": f"{type(exc).__name__}: {exc}; "
                             f"diagnostic also failed: {exc2}"}
    validation = report["validation"]
    unexplained = [j for j in validation["open_jumps"]
                   if j["status"] == "unexplained_jump"]
    ok = (validation["n_ohlc_errors"] == 0 and not unexplained)
    return {"symbol": symbol, "ok": ok, "report": report,
            "unexplained_jumps": unexplained}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate NEPSE stock data (Phase 1). "
                    "Missing files are reported, never crash the run.")
    parser.add_argument("--symbols", nargs="+", required=True,
                        help="e.g. --symbols NABIL  (or NABIL NICA ...)")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--registry",
                        default="data/reference/corporate_actions.csv")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="Allow PROVISIONAL actions to be applied "
                             "for testing only. Default: verified only.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    results = [validate_symbol(
        s, data_dir=args.data_dir, registry_path=args.registry,
        allow_provisional=args.allow_provisional) for s in args.symbols]
    if args.json:
        print(json.dumps(results, indent=2, default=str))
    else:
        for r in results:
            if "error" in r and "report" not in r:
                print(f"[{r['symbol']}] FAIL — {r['error']}")
                continue
            if "error" in r:
                # Diagnostic report was produced despite the error.
                print(f"[{r['symbol']}] FAIL — {r['error']}")
                v = r["report"]["validation"]
                print(f"    diagnostic: {v['n_sessions']} sessions, "
                      f"{v['n_ohlc_errors']} OHLC errors, "
                      f"{len(r['unexplained_jumps'])} unexplained jump(s), "
                      f"{v.get('n_long_gaps', 0)} long gap(s); "
                      f"CA verdicts: "
                      f"{r['report']['ca_validation']['verdict_counts']}")
                continue
            v = r["report"]["validation"]
            print(f"[{r['symbol']}] {'OK' if r['ok'] else 'FAIL'} — "
                  f"{v['n_sessions']} sessions, "
                  f"{v['n_ohlc_errors']} OHLC errors, "
                  f"{len(r['unexplained_jumps'])} unexplained jump(s), "
                  f"{v.get('n_long_gaps', 0)} long gap(s) "
                  f"({v.get('n_gaps', 0)} gaps in total, mostly weekends)")
            for j in r["unexplained_jumps"]:
                print(f"    unexplained {j['date']} "
                      f"open_ratio={j['open_ratio']}")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
