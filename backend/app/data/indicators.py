
import pandas as pd
def get_price_column(df: pd.DataFrame, column: str) -> str:
    """Use adjusted prices when available, otherwise use raw prices."""

    adjusted_column = f"adjusted_{column}"

    if adjusted_column in df.columns:
        return adjusted_column

    return column

def get_volume_column(df: pd.DataFrame) -> str:
    """adjusted_traded_quantity when present, else raw quantity."""

    if "adjusted_traded_quantity" in df.columns:
        return "adjusted_traded_quantity"

    return "traded_quantity"


def add_sma(df: pd.DataFrame) -> pd.DataFrame:
    """Add 20-session and 50-session Simple Moving Averages."""

    df = df.copy()
    price_column = get_price_column(df, "close")

    df["SMA_20"] = df[price_column].rolling(window=20).mean()
    df["SMA_50"] = df[price_column].rolling(window=50).mean()

    return df

def add_rsi(
    df: pd.DataFrame,
    period: int = 14
) -> pd.DataFrame:
    """Add RSI using adjusted closing prices when available."""

    if period <= 0:
        raise ValueError("RSI period must be positive.")

    df = df.copy()
    price_column = get_price_column(df, "close")

    delta = df[price_column].diff()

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
    """Add MACD using adjusted closing prices when available."""

    df = df.copy()
    price_column = get_price_column(df, "close")

    ema_12 = df[price_column].ewm(
        span=12,
        adjust=False
    ).mean()

    ema_26 = df[price_column].ewm(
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
def add_bollinger_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Add 20-session Bollinger Bands using adjusted closing prices."""

    df = df.copy()
    price_column = get_price_column(df, "close")

    middle_band = df[price_column].rolling(window=20).mean()
    standard_deviation = df[price_column].rolling(window=20).std()

    df["BB_Middle"] = middle_band
    df["BB_Upper"] = middle_band + (2 * standard_deviation)
    df["BB_Lower"] = middle_band - (2 * standard_deviation)

    return df

def add_atr(
    df: pd.DataFrame,
    period: int = 14
) -> pd.DataFrame:
    """Add ATR using adjusted OHLC prices when available."""

    if period <= 0:
        raise ValueError("ATR period must be positive.")

    df = df.copy()

    high_column = get_price_column(df, "high")
    low_column = get_price_column(df, "low")
    close_column = get_price_column(df, "close")

    previous_close = df[close_column].shift(1)

    high_low = df[high_column] - df[low_column]
    high_previous_close = (df[high_column] - previous_close).abs()
    low_previous_close = (df[low_column] - previous_close).abs()

    true_range = pd.concat(
        [high_low, high_previous_close, low_previous_close],
        axis=1
    ).max(axis=1)

    df["ATR_14"] = true_range.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    return df
def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 20-day average volume and volume ratio.
    """

    df = df.copy()

    vol_col = get_volume_column(df)

    df["Volume_SMA_20"] = (
        df[vol_col]
        .rolling(window=20)
        .mean()
    )

    df["Volume_Ratio"] = (
        df[vol_col] / df["Volume_SMA_20"]
    )

    return df    

def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all technical indicators to stock data.
    """

    df = add_sma(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_atr(df)
    df = add_volume_indicators(df)

    return df    
