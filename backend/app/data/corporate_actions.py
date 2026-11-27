
import pandas as pd


PRICE_COLUMNS = ["open", "high", "low", "close"]


# Corporate actions registry.
# Historical factors are provisional until verified against
# official NEPSE records.

CORPORATE_ACTIONS = {
    "NICA": [
        {
            "effective_date": "2016-01-10",
            "adjustment_factor": 1 / 1.39,
            "source": "39% bonus share; provisional historical adjustment",
        },
        {
            "effective_date": "2026-11-27",
            "adjustment_factor": 250 / 325,
            "source": "Provisional manual reference-price adjustment",
        },
    ]
}
def get_corporate_actions(symbol: str) -> list[dict]:
    """
    Retrieve registered corporate actions for a stock.
    """

    return CORPORATE_ACTIONS.get(symbol.strip().upper(), [])


def adjust_price_history(
    df: pd.DataFrame,
    actions: list[dict]
) -> pd.DataFrame:
    """
    Create corporate-action-adjusted OHLC prices.

    Original raw prices remain unchanged.
    """

    required_columns = ["published_date", *PRICE_COLUMNS]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()

    df["published_date"] = pd.to_datetime(
        df["published_date"]
    )

    for column in PRICE_COLUMNS:
        df[f"adjusted_{column}"] = df[column]

    for action in actions:

        effective_date = pd.Timestamp(action["effective_date"])
        factor = float(action["adjustment_factor"])

        if not factor > 0:
            raise ValueError("Adjustment factor must be positive.")

        mask = df["published_date"] < effective_date

        for column in PRICE_COLUMNS:
            df.loc[mask, f"adjusted_{column}"] *= factor

    return df
