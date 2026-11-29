"""
Corporate actions for AlgoTrade-AI (NEPSE).

Replaces the old hand-typed ``CORPORATE_ACTIONS`` dict, which had no action
type, no book-closure / ex-date distinction, no volume adjustment, and
applied provisional factors silently.

Rules (NEPSE, cross-checked in the audit against NepseIQ / ShareHub /
CareerKyT):
  * Bonus:      P_adj = P_before / (1 + B)          factor = 1 / (1 + B)
  * Right:      P_adj = (P_before + R*V) / (1 + R)  factor depends on
                P_before, so it MUST be computed, never hand-typed.
                V is usually Rs 100 (face value).
  * Bonus+right: P_adj = (P_before + R*V) / (1 + B + R)
  * Split n-for-1: P_adj = P_before / n             factor = 1 / n
  * Cash dividend: NO NEPSE price adjustment. Factor = 1.0. Record it
                only; adjusting prices for cash is a bug.

Dates:
  * book_closure_date — register frozen; holders on that date are entitled.
  * ex_date — FIRST trading day AFTER book closure. The price adjusts
    that morning. Key all code to ex_date, derived from actual trading
    sessions in the CSV, never from weekday arithmetic (the NEPSE week
    changed in April 2026 and festival closures are long).

Safety rules (Aayush's rule: data accuracy first):
  * Never adjust on detection alone. Adjustment happens only for a
    registered action in the CSV registry.
  * Provisional actions are NEVER applied unless the caller explicitly
    passes allow_provisional=True. The default is to raise.
  * Raw columns are never touched. Adjustment adds adjusted_* columns.
  * Cash dividends never change a price or a quantity.

CORRECTIONS to the audit's draft (found while writing this file, be
careful — the draft had two bugs):
  1. Volume: adjusted quantity must be multiplied by share_multiplier(),
     NOT by the price factor. Bonus 5%: price x0.9524, quantity x1.05,
     so traded_amount is preserved (0.9524 x 1.05 = 1.0). The draft's
     ``*= factor`` for quantity would have made amount x0.907 — wrong.
  2. ca_factor_applied: it must be multiplied per row (``*= factor``),
     not assigned a running cumulative to the whole mask. Assigning
     the cumulative overwrites rows between two ex-dates with the
     product of BOTH factors, when they should only carry the later one.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close"]
REQUIRED_COLUMNS = ["published_date", "open", "high", "low", "close",
                    "traded_quantity"]

ACTION_TYPES = ("bonus", "right", "bonus_right", "split", "cash_dividend")
STATUSES = ("provisional", "verified")


def _to_date(value: Union[str, date, pd.Timestamp]) -> date:
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        return value
    return pd.to_datetime(value).date()


@dataclass(frozen=True)
class CorporateAction:
    """One corporate action, as data — never as a hand-typed factor."""

    symbol: str
    action_type: str            # bonus | right | bonus_right | split | cash_dividend
    book_closure_date: date
    ex_date: date               # first trading day AFTER book closure
    bonus_pct: float = 0.0      # e.g. 0.05 for 5%
    right_ratio: float = 0.0    # e.g. 1.0 for 1:1
    right_price: float = 100.0  # Rs, usually face value
    split_ratio: float = 0.0    # e.g. 2.0 for 2-for-1
    cash_pct: float = 0.0       # recorded only; never adjusts price
    fiscal_year: str = ""
    source: str = ""            # e.g. "NEPSE notice 2026-09-07"
    status: str = "provisional"  # provisional | verified
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.strip():
            raise ValueError("CorporateAction needs a symbol")
        object.__setattr__(self, "symbol", self.symbol.strip().upper())
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"Unknown action_type: {self.action_type!r} "
                             f"(expected one of {ACTION_TYPES})")
        if self.status not in STATUSES:
            raise ValueError(f"Unknown status: {self.status!r}")
        if self.ex_date < self.book_closure_date:
            raise ValueError(
                f"{self.symbol} {self.ex_date}: ex_date is before "
                f"book_closure_date {self.book_closure_date}")
        if self.bonus_pct < 0 or self.right_ratio < 0 or self.cash_pct < 0:
            raise ValueError("bonus_pct / right_ratio / cash_pct must be >= 0")
        if self.action_type in ("bonus", "bonus_right") and self.bonus_pct <= 0:
            raise ValueError(f"{self.action_type} needs bonus_pct > 0")
        if self.action_type in ("right", "bonus_right") and self.right_ratio <= 0:
            raise ValueError(f"{self.action_type} needs right_ratio > 0")
        if self.action_type == "right" and self.right_price <= 0:
            raise ValueError("right needs right_price > 0")
        if self.action_type == "split" and self.split_ratio <= 0:
            raise ValueError("split needs split_ratio > 0")

    # -- factors ---------------------------------------------------------
    def price_factor(self, price_before: float) -> float:
        """Factor to multiply PRE-ex-date prices by. Cash -> 1.0.

        price_before is the raw close of the last session before ex_date.
        For rights this is essential: the factor depends on it.
        """
        if price_before is None or float(price_before) <= 0:
            raise ValueError("price_before must be a positive number")
        price_before = float(price_before)
        if self.action_type == "cash_dividend":
            return 1.0
        if self.action_type == "bonus":
            return 1.0 / (1.0 + self.bonus_pct)
        if self.action_type == "split":
            return 1.0 / self.split_ratio
        if self.action_type == "right":
            return ((price_before + self.right_ratio * self.right_price)
                    / (price_before * (1.0 + self.right_ratio)))
        if self.action_type == "bonus_right":
            return ((price_before + self.right_ratio * self.right_price)
                    / (price_before * (1.0 + self.bonus_pct + self.right_ratio)))
        raise ValueError(f"Unknown action type: {self.action_type}")

    def share_multiplier(self) -> float:
        """How much the share count grows. Used for volume + holdings."""
        if self.action_type == "bonus":
            return 1.0 + self.bonus_pct
        if self.action_type == "right":
            return 1.0 + self.right_ratio
        if self.action_type == "bonus_right":
            return 1.0 + self.bonus_pct + self.right_ratio
        if self.action_type == "split":
            return self.split_ratio
        return 1.0  # cash_dividend

    def adjusts_price(self) -> bool:
        """True only if this action changes OHLC prices."""
        return self.action_type != "cash_dividend"


# -- registry (CSV, not code) -------------------------------------------
CSV_COLUMNS = [
    "symbol", "action_type", "book_closure_date", "ex_date",
    "bonus_pct", "right_ratio", "right_price", "split_ratio", "cash_pct",
    "fiscal_year", "source", "status", "notes",
]


def _float_or(row: dict, key: str, default: float = 0.0) -> float:
    raw = (row.get(key) or "").strip() if isinstance(row.get(key), str) else row.get(key)
    if raw in (None, ""):
        return default
    return float(raw)


def load_corporate_actions(
    csv_path: Union[str, Path],
    symbol: Optional[str] = None,
) -> list[CorporateAction]:
    """Read the registry CSV. Returns all actions, or only one symbol's.

    Raises FileNotFoundError with a clear message if the registry is missing.
    Blank / malformed rows raise ValueError — a bad registry must fail
    loudly, never silently load half the actions.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Corporate-action registry not found: {path}. "
            "Expected data/reference/corporate_actions.csv")
    actions: list[CorporateAction] = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for lineno, row in enumerate(reader, start=2):
            if not (row.get("symbol") or "").strip():
                continue  # blank line
            try:
                action = CorporateAction(
                    symbol=row["symbol"],
                    action_type=(row.get("action_type") or "").strip(),
                    book_closure_date=_to_date(row["book_closure_date"]),
                    ex_date=_to_date(row["ex_date"]),
                    bonus_pct=_float_or(row, "bonus_pct"),
                    right_ratio=_float_or(row, "right_ratio"),
                    right_price=_float_or(row, "right_price", 100.0),
                    split_ratio=_float_or(row, "split_ratio"),
                    cash_pct=_float_or(row, "cash_pct"),
                    fiscal_year=(row.get("fiscal_year") or "").strip(),
                    source=(row.get("source") or "").strip(),
                    status=(row.get("status") or "provisional").strip(),
                    notes=(row.get("notes") or "").strip(),
                )
            except Exception as exc:  # noqa: BLE001 — re-raise with context
                raise ValueError(
                    f"{path}:{lineno}: bad corporate-action row {row}: {exc}"
                ) from exc
            if symbol is None or action.symbol == symbol.strip().upper():
                actions.append(action)
    return sorted(actions, key=lambda a: (a.symbol, a.ex_date))


def load_corporate_actions_for_symbol(
    csv_path: Union[str, Path], symbol: str
) -> list[CorporateAction]:
    return load_corporate_actions(csv_path, symbol=symbol)


# -- backward compatibility ----------------------------------------------
# The old module had an in-code CORPORATE_ACTIONS dict and a
# get_corporate_actions(symbol) returning list[dict]. The registry now
# lives in data/reference/corporate_actions.csv and the typed model is
# CorporateAction. Existing callers (features.build_multi_stock_dataset)
# still call this name, so keep it: it returns list[CorporateAction]
# from the CSV, or [] when the registry file is not present yet.
# It applies nothing — adjustment happens only in
# adjust_price_history(), which refuses provisional actions unless
# explicitly allowed.
DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parents[3]
    / "data" / "reference" / "corporate_actions.csv"
)


def get_corporate_actions(
    symbol: str,
    registry_path: Union[str, Path] = DEFAULT_REGISTRY_PATH,
) -> list[CorporateAction]:
    """Registered actions for one symbol, from the CSV registry.

    Returns [] when the registry file does not exist yet.
    """
    path = Path(registry_path)
    if not path.exists():
        return []
    return load_corporate_actions(path, symbol=symbol)


# -- adjustment -----------------------------------------------------------
def adjust_price_history(
    df: pd.DataFrame,
    actions: Iterable[CorporateAction],
    *,
    allow_provisional: bool = False,
) -> pd.DataFrame:
    """Add adjusted OHLC + adjusted quantity + flags. Raw columns untouched.

    Actions are applied oldest-first. Each price factor is computed from
    the RAW close of the last session before that action's ex-date
    (using the already-adjusted series would compound the factor twice).

    Raises:
      ValueError — a provisional action is present and allow_provisional
        is False; two price-adjusting actions share an ex-date; an
        ex-date is before the first session or after the last session
        in the data (that usually means the ex-date is wrong — e.g. a
        book-closure date was used instead of the first trading day
        after it); a required column is missing.
    """
    actions = sorted(actions, key=lambda a: a.ex_date)
    if not actions:
        out = df.copy()
        out["published_date"] = pd.to_datetime(out["published_date"])
        for col in PRICE_COLUMNS:
            out[f"adjusted_{col}"] = out[col]
        out["adjusted_traded_quantity"] = out["traded_quantity"]
        out["is_ex_date"] = False
        out["ca_factor_applied"] = 1.0
        return out

    provisional = [a for a in actions if a.status != "verified"]
    if provisional and not allow_provisional:
        names = ", ".join(
            f"{a.symbol} {a.ex_date} ({a.action_type}, {a.status})"
            for a in provisional)
        raise ValueError(
            "Refusing to adjust with provisional corporate actions "
            f"(pass allow_provisional=True only for testing): {names}. "
            "Verify them against NEPSE / official notices first.")

    seen_ex_dates: dict[date, CorporateAction] = {}
    for action in actions:
        if not action.adjusts_price():
            continue
        if action.ex_date in seen_ex_dates:
            raise ValueError(
                f"Two price-adjusting actions share ex-date {action.ex_date}: "
                f"{seen_ex_dates[action.ex_date]} and {action}. "
                "Fix the registry — one ex-date, one adjustment.")
        seen_ex_dates[action.ex_date] = action

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out["published_date"] = pd.to_datetime(out["published_date"])
    out = out.sort_values("published_date").reset_index(drop=True)
    for col in PRICE_COLUMNS:
        out[f"adjusted_{col}"] = out[col].astype(float)
    out["adjusted_traded_quantity"] = out["traded_quantity"].astype(float)
    out["is_ex_date"] = False
    out["ca_factor_applied"] = 1.0

    first_date = out["published_date"].dt.date.min()
    last_date = out["published_date"].dt.date.max()

    for action in actions:
        if not action.adjusts_price():
            # Cash dividend: recorded only. No price, volume or flag change.
            continue
        if action.ex_date <= first_date:
            raise ValueError(
                f"{action.symbol}: ex-date {action.ex_date} is on/before "
                f"the first session {first_date} — no pre-action price "
                "exists to compute the factor from.")
        if action.ex_date > last_date:
            raise ValueError(
                f"{action.symbol}: ex-date {action.ex_date} is after the "
                f"last session {last_date} in this data file.")
        before = out.loc[out["published_date"].dt.date < action.ex_date, "close"]
        if before.empty:
            raise ValueError(
                f"{action.symbol}: no session before ex-date {action.ex_date}")
        factor = action.price_factor(float(before.iloc[-1]))
        if not (0 < factor <= 1.0):
            raise ValueError(
                f"{action.symbol} {action.ex_date}: implausible factor "
                f"{factor} — check bonus/right/split parameters.")
        mask = out["published_date"].dt.date < action.ex_date
        for col in PRICE_COLUMNS:
            out.loc[mask, f"adjusted_{col}"] = (
                out.loc[mask, f"adjusted_{col}"] * factor)
        # Quantity grows by share_multiplier, NOT by the price factor.
        # Bonus 5%: price x0.9524, quantity x1.05, amount preserved.
        out.loc[mask, "adjusted_traded_quantity"] = (
            out.loc[mask, "adjusted_traded_quantity"]
            * action.share_multiplier())
        # Per-row cumulative factor: multiply, do not assign a running total.
        out.loc[mask, "ca_factor_applied"] = (
            out.loc[mask, "ca_factor_applied"] * factor)
        ex_mask = out["published_date"].dt.date == action.ex_date
        if not ex_mask.any():
            raise ValueError(
                f"{action.symbol}: ex-date {action.ex_date} is not a "
                "trading session in this data file. It is probably a "
                "book-closure date — correct it to the first trading "
                "session after book closure.")
        out.loc[ex_mask, "is_ex_date"] = True
    return out


def adjust_holding_for_actions(
    quantity: float, actions: Iterable[CorporateAction]
) -> float:
    """Phase 6 helper (not used yet): shares held after bonus/right/split.

    Cash dividends do not change the share count. Provisional actions
    are ignored here — holdings must only change on verified actions.
    """
    qty = float(quantity)
    for action in actions:
        if action.status != "verified":
            continue
        qty *= action.share_multiplier()
    return qty
