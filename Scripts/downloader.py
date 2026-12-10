# scripts/downloader.py

import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta
from config import STOCKS, RAW_DATA_DIR

os.makedirs(RAW_DATA_DIR, exist_ok=True)


def download_1min_data(symbol: str, weeks_back: int = 4) -> pd.DataFrame:
    """
    Download 1-minute OHLCV data for a stock.
    yfinance limits 1m data to 7 days per call, so we loop week by week.
    """
    all_data = []
    end_date = datetime.now()

    print(f"Downloading 1-min data for {symbol}...")

    for i in range(weeks_back):
        start = end_date - timedelta(days=7)
        try:
            df = yf.download(
                symbol,
                start=start.strftime("%Y-%m-%d"),
                end=end_date.strftime("%Y-%m-%d"),
                interval="1m",
                progress=False,
                auto_adjust=True,
            )
            if not df.empty:
                all_data.append(df)
                print(f"  Week {i+1}: {len(df)} rows from {start.date()} to {end_date.date()}")
            else:
                print(f"  Week {i+1}: No data returned")
        except Exception as e:
            print(f"  Week {i+1} failed: {e}")

        end_date = start  # move window back

    if not all_data:
        print(f"  No data retrieved for {symbol}")
        return pd.DataFrame()

    combined = pd.concat(all_data).drop_duplicates().sort_index()
    return combined


def download_daily_data(symbol: str, years: int = 2) -> pd.DataFrame:
    """
    Download daily OHLCV data (goes back years).
    """
    print(f"Downloading daily data for {symbol}...")
    start = (datetime.now() - timedelta(days=years * 365)).strftime("%Y-%m-%d")
    df = yf.download(symbol, start=start, interval="1d", progress=False, auto_adjust=True)
    print(f"  Got {len(df)} daily rows")
    return df


def filter_market_hours(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only NSE market hours: 9:15 AM to 3:30 PM IST.
    """
    if df.empty:
        return df

    df.index = pd.to_datetime(df.index)

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    df.index = df.index.tz_convert("Asia/Kolkata")

    market_open  = pd.Timestamp("09:15", tz="Asia/Kolkata").time()
    market_close = pd.Timestamp("15:30", tz="Asia/Kolkata").time()

    df = df[(df.index.time >= market_open) & (df.index.time <= market_close)]

    # Drop weekends
    df = df[df.index.dayofweek < 5]

    return df


def save_data(df: pd.DataFrame, symbol: str, interval: str):
    """Save dataframe to CSV."""
    clean_symbol = symbol.replace(".NS", "").replace(".BO", "")
    filename = f"{RAW_DATA_DIR}{clean_symbol}_{interval}.csv"
    df.to_csv(filename)
    print(f"  Saved: {filename} ({len(df)} rows)")


def main():
    for symbol in STOCKS:
        print(f"\n{'='*40}")
        print(f"Processing: {symbol}")
        print(f"{'='*40}")

        # 1-minute data (last 24 weeks)
        df_1m = download_1min_data(symbol, weeks_back=4)
        if not df_1m.empty:
            df_1m = filter_market_hours(df_1m)
            save_data(df_1m, symbol, "1m")

        # Daily data (2 years)
        df_daily = download_daily_data(symbol, years=2)
        if not df_daily.empty:
            save_data(df_daily, symbol, "1d")

    print("\n✓ All downloads complete!")


if __name__ == "__main__":
    main()