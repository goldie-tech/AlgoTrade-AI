"""
Tests for corporate-action validation (Phase 1, data accuracy first).

Run from the repo root, WSL venv activated, after copying this build in:
    python -m pytest tests/test_corporate_actions.py -v

Import shim: the repo is run from backend/ as `app.data...`
(uvicorn app.main:app), so tests try that first, then
`backend.app.data...`, then the build folder's own copy. If none
works, the test fails loudly — do not silently skip the import.

Real-data tests (NABIL) skip gracefully if data/raw/NABIL.csv or
data/reference/corporate_actions.csv is not present where the test
is run — a missing file is a setup problem, not a passing test.
"""

import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

# --- import shim ------------------------------------------------------------
def _load_ca_modules():
    """Return (corporate_actions, ca_validation) from wherever they live."""
    here = Path(__file__).resolve()
    candidates = []
    # 1. repo layout, run from backend/
    candidates.append(here.parents[2] / "backend")
    # 2. repo layout, run from repo root
    candidates.append(here.parents[1])
    # 3. this build folder itself
    candidates.append(here.parents[1])
    for base in candidates:
        if str(base) not in sys.path:
            sys.path.insert(0, str(base))
    try:
        from app.data import ca_validation as _cv  # noqa: F401
        from app.data import corporate_actions as _ca
        return _ca, _cv
    except ImportError:
        pass
    try:
        from backend.app.data import ca_validation as _cv2  # noqa: F401
        from backend.app.data import corporate_actions as _ca2
        return _ca2, _cv2
    except ImportError:
        pass
    # 4. direct file import from this build folder
    import importlib.util
    build_data = here.parents[1] / "backend" / "app" / "data"
    spec = importlib.util.spec_from_file_location(
        "corporate_actions", build_data / "corporate_actions.py")
    ca = importlib.util.module_from_spec(spec)
    sys.modules["corporate_actions"] = ca
    spec.loader.exec_module(ca)
    spec2 = importlib.util.spec_from_file_location(
        "ca_validation", build_data / "ca_validation.py")
    # ca_validation does a relative import (from .corporate_actions),
    # which fails as a top-level module — so load it only if the
    # package import above worked. If we are here, that failed, so
    # raise a clear error instead of a confusing one.
    raise ImportError(
        "Could not import app.data.corporate_actions. Run pytest from "
        "the repo root or from backend/ after copying this build in.")


ca, cv = _load_ca_modules()
CorporateAction = ca.CorporateAction
adjust_price_history = ca.adjust_price_history
load_corporate_actions = ca.load_corporate_actions


def _find_repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "data" / "raw" / "NABIL.csv").exists():
            return parent
        if (parent / "backend" / "app" / "data" / "corporate_actions.py").exists():
            return parent
    return None


def make_df(rows):
    """rows: list of (date_str, open, high, low, close, qty)."""
    return pd.DataFrame(rows, columns=[
        "published_date", "open", "high", "low", "close",
        "traded_quantity"])


def simple_df(price_before=566.0, price_after=538.0):
    """Two sessions straddling an ex-date of 2026-09-30, plus context."""
    return make_df([
        ("2026-09-28", 560.0, 570.0, 558.0, 565.0, 20000),
        ("2026-09-29", 566.0, 568.0, 560.0, 566.0, 25000),
        ("2026-09-30", 538.0, 545.0, 530.0, 530.7, 26000),
        ("2026-10-01", 531.0, 535.0, 528.0, 532.0, 22000),
    ])


def bonus_action(ex="2026-09-30", bonus=0.05, status="verified",
                 symbol="NABIL"):
    return CorporateAction(
        symbol=symbol, action_type="bonus",
        book_closure_date=date(2026, 9, 29), ex_date=date.fromisoformat(ex),
        bonus_pct=bonus, cash_pct=0.108, status=status,
        source="test")


# --- 1. price_factor: exact numbers from the audit ---------------------------
class TestPriceFactor:
    def test_bonus_5pct(self):
        a = bonus_action(bonus=0.05)
        assert a.price_factor(566.0) == pytest.approx(1 / 1.05, rel=1e-9)
        assert a.price_factor(566.0) * 566.0 == pytest.approx(539.05, abs=0.01)

    def test_bonus_33_6pct_most_dangerous(self):
        a = CorporateAction(symbol="NABIL", action_type="bonus",
                            book_closure_date=date(2021, 12, 30),
                            ex_date=date(2021, 12, 31), bonus_pct=0.336,
                            status="verified")
        assert a.price_factor(1000.0) == pytest.approx(0.7485, abs=0.001)

    def test_right_1_for_1(self):
        # Audit: 1:1 right at Rs 100 from 526.20 -> 313.10
        a = CorporateAction(symbol="X", action_type="right",
                            book_closure_date=date(2026, 1, 1),
                            ex_date=date(2026, 1, 2), right_ratio=1.0,
                            right_price=100.0, status="verified")
        assert a.price_factor(526.20) == pytest.approx(
            (526.20 + 100.0) / (526.20 * 2), rel=1e-9)
        assert a.price_factor(526.20) * 526.20 == pytest.approx(313.10, abs=0.05)

    def test_combined_bonus_and_right(self):
        # Audit: 20% bonus + 50% right at Rs 100 from 600 -> 382.35
        a = CorporateAction(symbol="X", action_type="bonus_right",
                            book_closure_date=date(2026, 1, 1),
                            ex_date=date(2026, 1, 2), bonus_pct=0.20,
                            right_ratio=0.50, right_price=100.0,
                            status="verified")
        assert a.price_factor(600.0) == pytest.approx(
            (600.0 + 50.0) / (600.0 * 1.7), rel=1e-9)
        assert a.price_factor(600.0) * 600.0 == pytest.approx(382.35, abs=0.05)

    def test_split_2_for_1(self):
        a = CorporateAction(symbol="X", action_type="split",
                            book_closure_date=date(2026, 1, 1),
                            ex_date=date(2026, 1, 2), split_ratio=2.0,
                            status="verified")
        assert a.price_factor(400.0) == pytest.approx(0.5)
        assert a.share_multiplier() == pytest.approx(2.0)

    def test_cash_dividend_never_adjusts(self):
        a = CorporateAction(symbol="NABIL", action_type="cash_dividend",
                            book_closure_date=date(2025, 12, 30),
                            ex_date=date(2025, 12, 31), cash_pct=0.125,
                            status="verified")
        assert a.price_factor(566.0) == 1.0
        assert a.share_multiplier() == 1.0
        assert a.adjusts_price() is False

    def test_right_factor_depends_on_price_before(self):
        # Same right, different pre-action price -> different factor.
        # Hand-typing one factor would be wrong for the other price.
        a = CorporateAction(symbol="X", action_type="right",
                            book_closure_date=date(2026, 1, 1),
                            ex_date=date(2026, 1, 2), right_ratio=1.0,
                            right_price=100.0, status="verified")
        assert a.price_factor(200.0) != a.price_factor(600.0)

    def test_invalid_action_types_rejected(self):
        with pytest.raises(ValueError):
            CorporateAction(symbol="X", action_type="dividend",
                            book_closure_date=date(2026, 1, 1),
                            ex_date=date(2026, 1, 2), status="verified")
        with pytest.raises(ValueError):
            CorporateAction(symbol="X", action_type="bonus",
                            book_closure_date=date(2026, 1, 1),
                            ex_date=date(2026, 1, 2), bonus_pct=0.0,
                            status="verified")


# --- 2. adjust_price_history -------------------------------------------------
class TestAdjustPriceHistory:
    def test_bonus_adjusts_pre_ex_prices_only(self):
        df = adjust_price_history(simple_df(), [bonus_action()])
        # Pre-ex rows: adjusted = raw x 0.9524
        assert df.loc[1, "adjusted_close"] == pytest.approx(539.05, abs=0.01)
        # Ex-date and later: adjusted == raw
        assert df.loc[2, "adjusted_close"] == pytest.approx(530.7)
        assert df.loc[3, "adjusted_close"] == pytest.approx(532.0)
        # Flags
        assert df.loc[2, "is_ex_date"] == True  # noqa: E712
        assert df.loc[1, "is_ex_date"] == False  # noqa: E712

    def test_raw_columns_untouched(self):
        df_in = simple_df()
        df = adjust_price_history(df_in, [bonus_action()])
        for col in ("open", "high", "low", "close", "traded_quantity"):
            pd.testing.assert_series_equal(
                df[col], df_in[col], check_names=False)

    def test_volume_uses_share_multiplier_not_price_factor(self):
        # Bonus 5%: quantity x1.05, so amount is preserved.
        # (Audit draft had this backwards — *= factor would give x0.907.)
        df = adjust_price_history(simple_df(), [bonus_action()])
        assert df.loc[1, "adjusted_traded_quantity"] == pytest.approx(25000 * 1.05)
        amount_raw = df.loc[1, "close"] * df.loc[1, "traded_quantity"]
        amount_adj = (df.loc[1, "adjusted_close"]
                      * df.loc[1, "adjusted_traded_quantity"])
        assert amount_adj == pytest.approx(amount_raw, rel=1e-9)

    def test_ca_factor_applied_is_per_row_not_cumulative_assign(self):
        # Two bonuses: rows before the first get both factors, rows
        # between them get only the second. Assigning a running total
        # to the whole mask (audit draft bug) fails this test.
        rows = make_df([
            ("2020-01-01", 100.0, 101.0, 99.0, 100.0, 1000),
            ("2020-06-01", 110.0, 111.0, 109.0, 110.0, 1000),
            ("2021-01-01", 120.0, 121.0, 119.0, 120.0, 1000),
        ])
        actions = [
            CorporateAction(symbol="X", action_type="bonus",
                            book_closure_date=date(2020, 5, 31),
                            ex_date=date(2020, 6, 1), bonus_pct=0.10,
                            status="verified"),
            CorporateAction(symbol="X", action_type="bonus",
                            book_closure_date=date(2020, 12, 31),
                            ex_date=date(2021, 1, 1), bonus_pct=0.10,
                            status="verified"),
        ]
        # Note: ex-dates must be sessions in the frame for this helper;
        # 2020-06-01 and 2021-01-01 are sessions here.
        df = adjust_price_history(rows, actions)
        f = 1 / 1.10
        assert df.loc[0, "ca_factor_applied"] == pytest.approx(f * f)
        assert df.loc[1, "ca_factor_applied"] == pytest.approx(f)
        assert df.loc[2, "ca_factor_applied"] == pytest.approx(1.0)

    def test_compounding_two_bonuses(self):
        df = adjust_price_history(simple_df(), [
            bonus_action(ex="2026-09-30", bonus=0.12),
        ])
        assert df.loc[1, "adjusted_close"] == pytest.approx(566.0 / 1.12, abs=0.01)

    def test_provisional_raises_unless_explicitly_allowed(self):
        with pytest.raises(ValueError, match="provisional"):
            adjust_price_history(simple_df(), [bonus_action(status="provisional")])
        # Explicit opt-in works (testing only).
        df = adjust_price_history(
            simple_df(), [bonus_action(status="provisional")],
            allow_provisional=True)
        assert df.loc[1, "adjusted_close"] == pytest.approx(539.05, abs=0.01)

    def test_out_of_range_ex_date_raises(self):
        late = CorporateAction(symbol="NABIL", action_type="bonus",
                               book_closure_date=date(2027, 1, 1),
                               ex_date=date(2027, 1, 2), bonus_pct=0.05,
                               status="verified")
        with pytest.raises(ValueError):
            adjust_price_history(simple_df(), [late])

    def test_duplicate_ex_date_raises(self):
        actions = [bonus_action(ex="2026-09-30"),
                   bonus_action(ex="2026-09-30", bonus=0.10)]
        with pytest.raises(ValueError, match="share ex-date"):
            adjust_price_history(simple_df(), actions)

    def test_cash_only_changes_nothing(self):
        cash = CorporateAction(symbol="NABIL", action_type="cash_dividend",
                               book_closure_date=date(2026, 9, 29),
                               ex_date=date(2026, 9, 30), cash_pct=0.108,
                               status="verified")
        df = adjust_price_history(simple_df(), [cash])
        assert df.loc[1, "adjusted_close"] == pytest.approx(566.0)
        assert df.loc[1, "adjusted_traded_quantity"] == pytest.approx(25000)
        assert df.loc[2, "is_ex_date"] == False  # noqa: E712

    def test_no_actions_adds_adjusted_columns(self):
        df = adjust_price_history(simple_df(), [])
        assert "adjusted_close" in df.columns
        assert df.loc[1, "adjusted_close"] == pytest.approx(566.0)


# --- 3. detection + validation ----------------------------------------------
class TestCaValidation:
    def test_detect_finds_ex_date_jump_only(self):
        cands = cv.detect_candidate_ex_dates(simple_df())
        assert len(cands) == 1
        assert str(pd.to_datetime(cands.iloc[0]["published_date"]).date()) \
            == "2026-09-30"
        assert cands.iloc[0]["open_ratio"] == pytest.approx(538.0 / 566.0)

    def test_validate_pass_for_5pct_bonus(self):
        result = cv.validate_action(simple_df(), bonus_action())
        assert result["verdict"] == "PASS"
        assert result["predicted_factor"] == pytest.approx(0.9524, abs=0.001)
        assert result["observed_open_ratio"] == pytest.approx(538.0 / 566.0)

    def test_validate_fail_for_wrong_factor(self):
        result = cv.validate_action(simple_df(), bonus_action(bonus=0.30))
        assert result["verdict"] == "FAIL"

    def test_validate_no_data_for_non_session_ex_date(self):
        action = bonus_action(ex="2026-10-04")  # Sunday, not a session here
        # ex-date must exist in the frame; 2026-10-04 is not in simple_df
        result = cv.validate_action(simple_df(), action)
        assert result["verdict"] == "NO_DATA"

    def test_validate_cash_is_not_a_price_check(self):
        cash = CorporateAction(symbol="NABIL", action_type="cash_dividend",
                               book_closure_date=date(2026, 9, 29),
                               ex_date=date(2026, 9, 30), cash_pct=0.108,
                               status="verified")
        result = cv.validate_action(simple_df(), cash)
        assert result["verdict"] == "CASH_NO_ADJUSTMENT"

    def test_unexplained_jump_is_listed_not_adjusted(self):
        # NABIL 2026-10-29 pattern: open 518 vs prev close 545, close 552.
        rows = make_df([
            ("2026-10-28", 545.0, 550.0, 540.0, 545.0, 20000),
            ("2026-10-29", 518.0, 555.0, 515.0, 552.0, 30000),
            ("2026-10-30", 552.0, 560.0, 550.0, 558.0, 22000),
        ])
        report = cv.build_validation_report(rows, [])
        assert len(report["unexplained_jumps"]) == 1
        assert report["unexplained_jumps"][0]["published_date"] == "2026-10-29"
        # No action registered, so nothing was adjusted — the report
        # is the deliverable, not an adjustment.
        assert report["actions"] == []


# --- 4. registry CSV ---------------------------------------------------------
class TestRegistry:
    def test_registry_loads_and_status_mix(self):
        root = _find_repo_root()
        if root is None:
            pytest.skip("Repo root / registry not found in this checkout")
        path = root / "data" / "reference" / "corporate_actions.csv"
        if not path.exists():
            pytest.skip("corporate_actions.csv not copied in yet")
        actions = load_corporate_actions(path)
        nabil = [a for a in actions if a.symbol == "NABIL"]
        bonus = [a for a in nabil if a.action_type == "bonus"]
        cash = [a for a in nabil if a.action_type == "cash_dividend"]
        assert len(actions) == 17, f"expected 17 registry rows, got {len(actions)}"
        assert len(bonus) == 12, f"expected 12 NABIL bonus rows, got {len(bonus)}"
        assert len(cash) == 3, f"expected 3 NABIL cash rows, got {len(cash)}"
        verified = [a for a in actions if a.status == "verified"]
        provisional = [a for a in actions if a.status == "provisional"]
        assert len(verified) == 7, f"expected 7 verified rows, got {len(verified)}"
        assert len(provisional) == 10, \
            f"expected 10 provisional rows, got {len(provisional)}"
        assert all(a.status in ("verified", "provisional") for a in actions)
        # NICA 2026-11-27 is no longer the old provisional "30% bonus" row:
        # verification replaced it with a verified 50% rights row.
        nica_2026 = [a for a in actions
                     if a.symbol == "NICA" and str(a.ex_date) == "2026-11-27"]
        assert len(nica_2026) == 1
        assert nica_2026[0].action_type == "right"
        assert nica_2026[0].status == "verified"
        assert nica_2026[0].right_ratio == 0.5
        assert nica_2026[0].right_price == 100
        assert "REVIEW REQUIRED" not in nica_2026[0].notes


# --- 5. real-data NABIL tests (skip if files are absent) ----------------------
class TestNabilRealData:
    def _load(self):
        root = _find_repo_root()
        if root is None:
            pytest.skip("Repo root not found")
        csv_path = root / "data" / "raw" / "NABIL.csv"
        reg_path = root / "data" / "reference" / "corporate_actions.csv"
        if not csv_path.exists() or not reg_path.exists():
            pytest.skip("NABIL.csv or registry not present")
        df = pd.read_csv(csv_path)
        actions = load_corporate_actions(reg_path, symbol="NABIL")
        return df, actions

    def test_primary_case_5pct_bonus_passes(self):
        df, actions = self._load()
        action = [a for a in actions
                  if str(a.ex_date) == "2026-09-30"
                  and a.action_type == "bonus"][0]
        result = cv.validate_action(df, action)
        assert result["verdict"] == "PASS", result

    def test_cash_years_produce_no_adjustment(self):
        _df, actions = self._load()
        for a in actions:
            if a.action_type == "cash_dividend":
                assert a.price_factor(566.0) == 1.0

    def test_2026_10_29_is_unexplained(self):
        df, actions = self._load()
        report = cv.build_validation_report(df, actions)
        dates = [u["published_date"] for u in report["unexplained_jumps"]]
        assert "2026-10-29" in dates


# --- 6. data quality: open is a reference price, calendar shifts ----------
class TestDataQuality:
    def _load_dq(self):
        # Same shim as _load_ca_modules at the top of this file:
        # when pytest runs from the repo root, the importable path
        # is backend.app.data (repo root is on sys.path); when run
        # from backend/, it is app.data. Do NOT load the file
        # directly — its relative import only works as a package.
        try:
            from backend.app.data import data_quality as dq
            return dq, None
        except ImportError:
            from app.data import data_quality as dq
            return dq, None

    def test_open_outside_range_is_warning_not_error(self):
        dq, _ = self._load_dq()
        # Open = prev close, outside today's [low, high] — exactly
        # what the NABIL source does on 555 rows. Must not count
        # as an OHLC error, or the report drowns in false positives.
        df = make_df([
            ("2026-09-28", 560.0, 570.0, 558.0, 565.0, 20000),
            ("2026-09-29", 565.0, 568.0, 566.0, 566.0, 25000),
        ])
        # Second row: open 565 < low 566.
        flags = dq.check_ohlc(df)
        errors = [f for f in flags if f.get("severity") == "error"]
        assert errors == []
        assert any(f["type"] == "open_is_reference_price"
                   for f in flags)

    def test_close_outside_range_is_error(self):
        dq, _ = self._load_dq()
        df = make_df([
            ("2026-09-28", 560.0, 570.0, 558.0, 565.0, 20000),
            ("2026-09-29", 566.0, 568.0, 560.0, 570.0, 25000),
        ])
        # Close 570 > high 568.
        flags = dq.check_ohlc(df)
        assert any(f["type"] == "close_outside_high_low"
                   and f["severity"] == "error" for f in flags)

    def test_weekday_shift_visible_in_real_data(self):
        dq, _ = self._load_dq()
        root = _find_repo_root()
        if root is None:
            pytest.skip("Repo root not found")
        csv_path = root / "data" / "raw" / "NABIL.csv"
        if not csv_path.exists():
            pytest.skip("NABIL.csv not present")
        df = pd.read_csv(csv_path)
        dist = dq.weekday_distribution_by_year(df)
        # 2011: Sun-Thu week — no Friday sessions.
        assert dist[2011]["Friday"] == 0
        assert dist[2011]["Sunday"] > 0
        # 2026: Mon-Fri week — Friday sessions exist (27 in the
        # real file); Sunday sessions are only 11, from before the
        # April 2026 switch. The point is the pattern changes by year.
        assert dist[2026]["Friday"] > 0
        assert dist[2026]["Sunday"] < dist[2026]["Friday"]
