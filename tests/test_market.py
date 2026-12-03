import pandas as pd

from app.data.market import load_index_history
from app.data.pipeline import (
    build_market_breadth,
    get_available_symbols,
)


def test_index_loader_preserves_rows_and_accepts_missing_quantity(tmp_path):
    path = tmp_path / "NEPSE_INDEX.csv"

    raw = pd.DataFrame({
        "published_date": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
        ],
        "open": [100, 101, 102],
        "high": [100, 101, 102],
        "low": [100, 101, 102],
        "close": [100, 101, 102],
        "per_change": [0, 1, 0.99],
        "traded_quantity": [None, None, None],
        "traded_amount": [0, 1000, 1200],
        "status": ["A", "A", "A"],
    })
    raw.to_csv(path, index=False)
    original_bytes = path.read_bytes()

    result = load_index_history("NEPSE", index_dir=tmp_path)

    assert len(result) == 3
    assert result["traded_quantity"].isna().all()
    assert result["index_ohlc_valid"].all()
    assert result["index_return_valid"].tolist() == [False, True, True]
    assert path.read_bytes() == original_bytes


def test_index_loader_flags_invalid_ohlc_and_adjacent_returns(tmp_path):
    path = tmp_path / "NEPSE_INDEX.csv"

    pd.DataFrame({
        "published_date": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
            "2026-01-04",
        ],
        "open": [100, 101, 102, 103],
        "high": [100, 99, 102, 103],
        "low": [100, 101, 102, 103],
        "close": [100, 101, 102, 103],
    }).to_csv(path, index=False)

    result = load_index_history("NEPSE", index_dir=tmp_path)

    assert result["index_ohlc_valid"].tolist() == [
        True, False, True, True
    ]
    assert result["index_return_valid"].tolist() == [
        False, False, False, True
    ]


def test_index_loader_flags_duplicate_dates(tmp_path):
    path = tmp_path / "NEPSE_INDEX.csv"

    pd.DataFrame({
        "published_date": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-02",
            "2026-01-03",
        ],
        "open": [100, 101, 101, 102],
        "high": [100, 101, 101, 102],
        "low": [100, 101, 101, 102],
        "close": [100, 101, 101, 102],
    }).to_csv(path, index=False)

    result = load_index_history("NEPSE", index_dir=tmp_path)

    assert len(result) == 4
    assert result["duplicate_date"].tolist() == [
        False, True, True, False
    ]
    assert result["index_return_valid"].tolist() == [
        False, False, False, False
    ]


def test_stock_symbol_discovery_excludes_index_files(tmp_path):
    for filename in [
        "NABIL.csv",
        "NICA.csv",
        "NEPSE_INDEX.csv",
        "NEPSE.csv",
    ]:
        (tmp_path / filename).touch()

    assert get_available_symbols(tmp_path) == ["NABIL", "NICA"]


def test_market_breadth_uses_adjusted_close():
    frames = {
        "NICA": pd.DataFrame({
            "published_date": pd.to_datetime([
                "2026-01-01",
                "2026-01-02",
            ]),
            # Raw close falls due to a corporate action.
            "close": [100, 50],
            # Adjusted close correctly reflects a price increase.
            "adjusted_close": [50, 55],
            "traded_amount": [1000, 1200],
        })
    }

    result = build_market_breadth(frames)

    assert len(result) == 1
    assert result.iloc[0]["advancers"] == 1
    assert result.iloc[0]["decliners"] == 0
    assert result.iloc[0]["breadth"] == 1

def test_index_return_remains_valid_when_only_open_is_invalid(tmp_path):
    path = tmp_path / "NEPSE_INDEX.csv"

    pd.DataFrame({
        "published_date": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
        ],
        "open": [100, 111, 101],
        "high": [100, 110, 103],
        "low": [100, 102, 101],
        "close": [100, 108, 102],
    }).to_csv(path, index=False)

    result = load_index_history("NEPSE", index_dir=tmp_path)

    assert result["index_ohlc_valid"].tolist() == [
        True, False, True
    ]

    assert result["index_close_range_valid"].tolist() == [
        True, True, True
    ]

    assert result["index_return_valid"].tolist() == [
        False, True, True
    ]

    assert abs(result.loc[1, "index_daily_return"] - 0.08) < 1e-10
    assert abs(
        result.loc[2, "index_daily_return"] - (102 / 108 - 1)
    ) < 1e-10