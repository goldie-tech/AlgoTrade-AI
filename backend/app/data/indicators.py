
import pandas as pd


def add_sma(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 20-day and 50-day Simple Moving Averages.
    """

    df = df.copy()

    df["SMA_20"] = df["close"].rolling(window=20).mean()

    df["SMA_50"] = df["close"].rolling(window=50).mean()

    return df

def add_rsi(
    df: pd.DataFrame,
    period: int = 14
) -> pd.DataFrame:
    """
    Add the Relative Strength Index (RSI).
    """

    df = df.copy()

    delta = df["close"].diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = average_gain / average_loss

    df["RSI_14"] = 100 - (100 / (1 + rs))

    df.loc[
        (average_loss == 0) & (average_gain > 0),
        "RSI_14"
    ] = 100

    df.loc[
        (average_gain == 0) & (average_loss == 0),
        "RSI_14"
    ] = 50

    return df

def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add MACD, Signal Line, and MACD Histogram.
    """

    df = df.copy()

    ema_12 = df["close"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema_26 = df["close"].ewm(
        span=26,
        adjust=False
    ).mean()

    df["MACD"] = ema_12 - ema_26

    df["MACD_Signal"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["MACD_Histogram"] = (
        df["MACD"] - df["MACD_Signal"]
    )

    return df
