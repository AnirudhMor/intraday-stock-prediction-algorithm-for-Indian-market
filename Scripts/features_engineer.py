# scripts/features_engineer.py

import pandas as pd
import numpy as np
import pandas_ta as ta
import os

RAW_DATA_DIR = "data/raw/"
FEATURES_DIR = "data/features/"
os.makedirs(FEATURES_DIR, exist_ok=True)

FUTURE_CANDLES = 5
BUY_THRESHOLD  = 0.0015
SELL_THRESHOLD = -0.0015


def load_stock(symbol: str) -> pd.DataFrame:
    path = f"{RAW_DATA_DIR}{symbol}_5m.csv"
    df = pd.read_csv(path, index_col=0)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[df["close"] != "Close"]
    df = df[df["close"] != "close"]
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df[df["close"] > 0]
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["rsi"] = ta.rsi(df["close"], length=14)

    macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
    df["macd"]        = macd.iloc[:, 0]
    df["macd_signal"] = macd.iloc[:, 1]
    df["macd_hist"]   = macd.iloc[:, 2]

    bb = ta.bbands(df["close"], length=20, std=2)
    bb_cols = bb.columns.tolist()
    df["bb_upper"] = bb[bb_cols[2]]
    df["bb_mid"]   = bb[bb_cols[1]]
    df["bb_lower"] = bb[bb_cols[0]]
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_pct"]   = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

    df["atr"] = ta.atr(df["high"], df["low"], df["close"], length=14)

    stoch = ta.stoch(df["high"], df["low"], df["close"])
    df["stoch_k"] = stoch.iloc[:, 0]
    df["stoch_d"] = stoch.iloc[:, 1]

    adx = ta.adx(df["high"], df["low"], df["close"], length=14)
    df["adx"]     = adx.iloc[:, 0]
    df["adx_pos"] = adx.iloc[:, 1]
    df["adx_neg"] = adx.iloc[:, 2]

    df["cci"] = ta.cci(df["high"], df["low"], df["close"], length=20)

    return df


def add_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    # EMAs — trend direction
    df["ema_9"]  = ta.ema(df["close"], length=9)
    df["ema_21"] = ta.ema(df["close"], length=21)
    df["ema_50"] = ta.ema(df["close"], length=50)

    # SMAs
    df["sma_20"] = ta.sma(df["close"], length=20)

    # VWAP — intraday fair value (resets each day)
    df["vwap"] = ta.vwap(df["high"], df["low"], df["close"], df["volume"])

    # Price vs VWAP (above = bullish, below = bearish)
    df["price_vs_vwap"] = (df["close"] - df["vwap"]) / df["vwap"]

    # Price vs EMAs
    df["price_vs_ema9"]  = (df["close"] - df["ema_9"])  / df["ema_9"]
    df["price_vs_ema21"] = (df["close"] - df["ema_21"]) / df["ema_21"]

    # EMA crossover signal (9 crosses 21)
    df["ema_cross"] = np.where(df["ema_9"] > df["ema_21"], 1, -1)

    # Volume features
    df["vol_sma20"]   = ta.sma(df["volume"], length=20)
    df["vol_ratio"]   = df["volume"] / df["vol_sma20"]   # >1.5 = volume spike

    # Candle body features
    df["candle_body"]   = (df["close"] - df["open"]) / df["open"]
    df["candle_range"]  = (df["high"] - df["low"]) / df["open"]
    df["upper_shadow"]  = (df["high"] - df[["open","close"]].max(axis=1)) / df["open"]
    df["lower_shadow"]  = (df[["open","close"]].min(axis=1) - df["low"]) / df["open"]

    # Returns
    df["return_1"]  = df["close"].pct_change(1)
    df["return_3"]  = df["close"].pct_change(3)
    df["return_5"]  = df["close"].pct_change(5)

    return df


def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    # Detect key reversal patterns manually (reliable and fast)

    body     = abs(df["close"] - df["open"])
    candle_range = df["high"] - df["low"]
    upper_shadow = df["high"] - df[["open","close"]].max(axis=1)
    lower_shadow = df[["open","close"]].min(axis=1) - df["low"]

    # Doji — body very small vs range (indecision)
    df["pat_doji"] = ((body / candle_range.replace(0, np.nan)) < 0.1).astype(int)

    # Hammer — small body, long lower shadow, at bottom (bullish reversal)
    df["pat_hammer"] = (
        (lower_shadow > 2 * body) &
        (upper_shadow < body) &
        (df["close"] > df["open"])
    ).astype(int)

    # Shooting star — small body, long upper shadow, at top (bearish reversal)
    df["pat_shooting_star"] = (
        (upper_shadow > 2 * body) &
        (lower_shadow < body) &
        (df["close"] < df["open"])
    ).astype(int)

    # Bullish engulfing — current candle fully wraps previous
    df["pat_bull_engulf"] = (
        (df["close"] > df["open"]) &
        (df["close"].shift(1) < df["open"].shift(1)) &
        (df["close"] > df["open"].shift(1)) &
        (df["open"] < df["close"].shift(1))
    ).astype(int)

    # Bearish engulfing
    df["pat_bear_engulf"] = (
        (df["close"] < df["open"]) &
        (df["close"].shift(1) > df["open"].shift(1)) &
        (df["close"] < df["open"].shift(1)) &
        (df["open"] > df["close"].shift(1))
    ).astype(int)

    # Pin bar — long tail, small body (reversal signal)
    df["pat_pin_bar"] = (
        (candle_range > 0) &
        (body / candle_range.replace(0, np.nan) < 0.25) &
        ((lower_shadow > 0.6 * candle_range) | (upper_shadow > 0.6 * candle_range))
    ).astype(int)

    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    # Future return over next FUTURE_CANDLES candles
    future_return = df["close"].shift(-FUTURE_CANDLES) / df["close"] - 1

    df["label"] = "HOLD"
    df.loc[future_return >= BUY_THRESHOLD,  "label"] = "BUY"
    df.loc[future_return <= SELL_THRESHOLD, "label"] = "SELL"

    # Also add numeric label for ML
    df["label_num"] = df["label"].map({"BUY": 1, "HOLD": 0, "SELL": -1})

    return df


def process_stock(symbol: str):
    print(f"\nProcessing {symbol}...")
    df = load_stock(symbol)
    print(f"  Loaded {len(df)} rows")

    df = add_momentum_indicators(df)
    df = add_price_action_features(df)
    df = add_candlestick_patterns(df)
    df = add_labels(df)

    # Drop rows with NaN (from indicator warm-up periods)
    before = len(df)
    df = df.dropna(subset=["rsi", "macd", "bb_upper", "vwap", "label"])
    after = len(df)
    print(f"  After dropping NaN warm-up rows: {after} rows (dropped {before - after})")

    # Label distribution
    dist = df["label"].value_counts()
    print(f"  Label distribution: {dist.to_dict()}")

    # Save
    out_path = f"{FEATURES_DIR}{symbol}_features.csv"
    df.to_csv(out_path)
    print(f"  Saved: {out_path} ({df.shape[1]} columns)")

    return df


def main():
    stocks = [
        "RELIANCE", "TCS", "HDFCBANK",
        "INFY", "ICICIBANK", "SBIN",
        "BAJFINANCE", "WIPRO"
    ]

    for stock in stocks:
        try:
            process_stock(stock)
        except FileNotFoundError:
            print(f"  Skipping {stock} — CSV not found in data/raw/")
        except Exception as e:
            print(f"  Error processing {stock}: {e}")

    print("\nWeek 2 complete! Feature CSVs saved to data/features/")


if __name__ == "__main__":
    main()