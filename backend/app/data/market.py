"""
Index, sector and market-level datasets — SCAFFOLDING ONLY.

Be honest about what is here and what is not:
  * What EXISTS in the repo today: individual-stock CSVs in
    data/raw/ (only NABIL.csv at HEAD f3f5ff2e), fetched from
    binayabaral/nepal-market-data. From those alone, market breadth
    (advancers / decliners) can be computed — see pipeline.
    build_market_breadth() — and that is implemented there.
  * What does NOT exist: any NEPSE index CSV, any sector-index CSV,
    and any symbol -> sector mapping. No index file was in the repo,
    no index source was named in the roadmap, and no sector list was
    provided. So this module does NOT invent index or sector data.

  The functions below are scaffolding: they define the exact file
  layout and column contract the data must arrive in, and they raise
  a clear FileNotFoundError telling Aayush exactly which file is
  missing and what to put in it. When he supplies the files, these
  functions work without a rewrite. Until then, calling them fails
  loudly instead of silently returning made-up numbers.

  See also MISSING_DATA.md in this build folder for the full list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

# Expected layout (all relative to the repo root):
INDEX_DIR = Path("data/raw/index")
SECTOR_MAP_PATH = Path("data/reference/symbol_sector.csv")

INDEX_COLUMNS = ["published_date", "open", "high", "low", "close",
                 "traded_quantity", "traded_amount"]
SECTOR_MAP_COLUMNS = ["symbol", "sector", "sub_sector"]


def expected_index_path(index_symbol: str) -> Path:
    """e.g. NEPSE -> data/raw/index/NEPSE.csv"""
    return INDEX_DIR / f"{index_symbol.strip().upper()}.csv"


def load_index_history(
    index_symbol: str,
    index_dir: Union[str, Path] = INDEX_DIR,
) -> pd.DataFrame:
    """Load an index CSV. Raises FileNotFoundError if it is not there.

    Required columns are the same OHLCV columns as a stock file, so
    the same pipeline (clean / validate) can be reused on the result.
    """
    symbol = index_symbol.strip().upper()
    path = Path(index_dir) / f"{symbol}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No index data for {symbol}: {path}. "
            "Index data is not in the repo yet — see MISSING_DATA.md "
            "for what file to add and where it comes from. "
            "Do not substitute a stock file for an index file.")
    df = pd.read_csv(path)
    missing = [c for c in INDEX_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{symbol} index file {path}: missing columns {missing}")
    df["published_date"] = pd.to_datetime(df["published_date"])
    return df.sort_values("published_date").reset_index(drop=True)


def load_symbol_sector_map(
    path: Union[str, Path] = SECTOR_MAP_PATH,
) -> dict[str, str]:
    """symbol -> sector, from data/reference/symbol_sector.csv.

    Raises FileNotFoundError with the template if the file is missing.
    The file is NOT created here with invented mappings — a wrong
    sector is worse than a missing one, because every sector-relative
    feature would then be wrong.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No symbol->sector map: {path}. Create it with columns "
            f"{SECTOR_MAP_COLUMNS} — one row per NEPSE symbol, sector "
            "as named by NEPSE (e.g. Commercial Banks, Hydropower, "
            "Finance, Manufacturing, Hotels, Trading, Microfinance, "
            "Life Insurance, Non Life Insurance, Investment, Others). "
            "See MISSING_DATA.md.")
    mapping = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in SECTOR_MAP_COLUMNS if c not in mapping.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return {row["symbol"].strip().upper(): row["sector"].strip()
            for _, row in mapping.iterrows() if row["symbol"].strip()}


def symbols_in_sector(
    sector: str,
    sector_map: dict[str, str],
) -> list[str]:
    """Symbols whose mapped sector matches (case-insensitive)."""
    wanted = sector.strip().lower()
    return sorted(s for s, sec in sector_map.items()
                  if sec.strip().lower() == wanted)


def build_sector_index_dataset(
    sector: str,
    index_dir: Union[str, Path] = INDEX_DIR,
) -> pd.DataFrame:
    """Load a sector-index CSV, e.g. sector='Commercial Banks'.

    File name is the sector name upper-cased with spaces replaced by
    underscores, e.g. data/raw/index/COMMERCIAL_BANKS.csv.
    Raises FileNotFoundError if it is not there — see MISSING_DATA.md.
    """
    filename = sector.strip().upper().replace(" ", "_") + ".csv"
    path = Path(index_dir) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"No sector-index data for {sector!r}: {path}. "
            "Sector index data is not in the repo yet — see MISSING_DATA.md.")
    df = pd.read_csv(path)
    missing = [c for c in INDEX_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Sector index {path}: missing columns {missing}")
    df["published_date"] = pd.to_datetime(df["published_date"])
    return df.sort_values("published_date").reset_index(drop=True)
