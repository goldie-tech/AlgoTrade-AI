
import pandas as pd
import pytest

from app.data.pipeline import (
    build_market_breadth,
    clean_history,
)


def make_stock_history(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "published_date",
            "open",
            "high",
            "low",
            "close",
            "traded_quantity",
        ],
    )


def test_clean_history_collapses_exact_duplicate_records():
    df = make_stock_history([
        ("2026-01-01", 100, 105, 95, 102, 1000),
        ("2026-01-01", 100, 105, 95, 102, 1000),
        ("2026-01-02", 102, 108, 100, 106, 1200),
    ])

    result, report = clean_history(df, symbol="TEST")

    assert len(result) == 2
    assert result["published_date"].is_unique
    assert report["dropped_duplicate_dates"] == 1
    assert report["rows_out"] == 2


def test_clean_history_rejects_conflicting_duplicate_dates():
    df = make_stock_history([
        ("2026-01-01", 100, 105, 95, 102, 1000),
        ("2026-01-01", 101, 106, 96, 103, 1100),
    ])

    with pytest.raises(
        ValueError,
        match="conflicting duplicate trading dates",
    ):
        clean_history(df, symbol="TEST")


def test_clean_history_drops_and_reports_infinite_prices():
    df = make_stock_history([
        ("2026-01-01", 100, 105, 95, 102, 1000),
        ("2026-01-02", float("inf"), 108, 100, 106, 1200),
        ("2026-01-03", 106, 110, 100, float("-inf"), 1300),
        ("2026-01-04", 106, 112, 104, 110, 1400),
    ])

    result, report = clean_history(df, symbol="TEST")

    assert len(result) == 2
    assert report["dropped_non_finite_price"] == 2
    assert result[["open", "high", "low", "close"]].map(
        lambda value: pd.notna(value) and abs(value) != float("inf")
    ).all().all()


def test_market_breadth_excludes_invalid_adjacent_closes():
    frames = {
        "TEST": pd.DataFrame({
            "published_date": pd.date_range(
                "2026-01-01",
                periods=6,
                freq="D",
            ),
            "close": [
                100,
                float("inf"),
                105,
                float("-inf"),
                110,
                115,
            ],
        })
    }

    result = build_market_breadth(frames)

    # Only the final pair (110 -> 115) has two valid closes.
    assert len(result) == 1
    assert result.iloc[0]["advancers"] == 1
    assert result.iloc[0]["decliners"] == 0
    assert result.iloc[0]["unchanged"] == 0
    assert result.iloc[0]["n_traded"] == 1
    assert result.iloc[0]["breadth"] == 1
