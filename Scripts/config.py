# scripts/config.py

# Stocks to download — NSE symbols with .NS suffix for yfinance
STOCKS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "BAJFINANCE.NS",
    "WIPRO.NS",
]

# Data settings
INTERVAL = "1m"        # 1-minute candles
DAILY_INTERVAL = "1d"  # daily candles for longer history
LOOKBACK_DAYS = 7      # yfinance 1m limit per request
DAILY_YEARS = 2        # years of daily data

# Paths
RAW_DATA_DIR = "data/raw/"