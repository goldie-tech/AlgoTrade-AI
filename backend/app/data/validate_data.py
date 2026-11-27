from app.data.nepse_csv import load_stock_history


for symbol in ["NABIL", "NICA"]:
    df = load_stock_history(symbol).sort_values("published_date").copy()

    df["Previous_Close"] = df["close"].shift(1)

    comparable = df["Previous_Close"].notna()

    open_equals_previous = (
        (df["open"] - df["Previous_Close"]).abs() < 0.001
    ) & comparable

    valid_ohlc = (
        (df["high"] >= df[["open", "low", "close"]].max(axis=1))
        & (df["low"] <= df[["open", "high", "close"]].min(axis=1))
        & (df["high"] >= df["low"])
    )

    # Add data quality flags
    df["ohlc_valid"] = valid_ohlc

    df["open_within_range"] = (
        (df["open"] >= df["low"])
        & (df["open"] <= df["high"])
    )

    print(f"\n{symbol}")
    print("Total records:", len(df))
    print("Open equals previous close:", open_equals_previous.sum())
    print("Valid OHLC records:", df["ohlc_valid"].sum())
    print("Invalid OHLC records:", (~df["ohlc_valid"]).sum())
    print("Open within range:", df["open_within_range"].sum())
    print(
        "Open equals previous close AND invalid OHLC:",
        (open_equals_previous & ~df["ohlc_valid"]).sum()
    )