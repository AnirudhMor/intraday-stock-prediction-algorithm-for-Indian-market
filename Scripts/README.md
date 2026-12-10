   # Stock Algo: Intraday Signal Dashboard for NSE
   # by: Anirudh Mor

A machine-learning system that generates BUY / SELL / HOLD signals for Indian
large-cap stocks from 5-minute candles and live news sentiment, shown on a
live Streamlit dashboard.

> **Disclaimer:** This is an educational project. It is not financial advice
> and does not place trades.

## Features

- Downloads NSE price data (yfinance) for 8 stocks: Reliance, TCS, HDFC Bank,
  Infosys, ICICI Bank, SBI, Bajaj Finance, Wipro
- 40+ engineered features: RSI, MACD, Bollinger Bands, ATR, Stochastic, ADX,
  CCI, VWAP, EMAs, volume ratio
- Candlestick pattern detection: Doji, Hammer, Shooting Star, Bullish and
  Bearish Engulfing, Pin Bar
- XGBoost classifier trained with SMOTE to handle class imbalance and a
  time-aware train/test split
- News sentiment from Google News RSS (TextBlob), combined with the model
  signal
- Live Streamlit dashboard with confidence scores, news headlines and a
  signal log

## How it works

```
yfinance 5-min candles -> feature engineering -> XGBoost -> BUY/SELL/HOLD
                                                    +
Google News RSS -> TextBlob sentiment -> confirm / weaken / upgrade the signal
```

Labels are created from the forward return over the next 5 candles
(+/- 0.15% threshold).

## Project structure

```
stock_algo/
├── scripts/
│   ├── config.py             # stock list and settings
│   ├── downloader.py         # downloads raw OHLCV data
│   ├── features_engineer.py  # indicators, patterns, labels
│   ├── train_model.py        # trains and saves the XGBoost model
│   ├── sentiment.py          # news fetching and sentiment scoring
│   └── dashboard.py          # Streamlit dashboard
├── data/                     # generated (raw, features, models)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd stock_algo
pip install -r requirements.txt
python -m textblob.download_corpora
```

## Usage

Run everything from the project root.

```bash
python scripts/downloader.py          # 1. download data
python scripts/features_engineer.py   # 2. build features and labels
python scripts/train_model.py         # 3. train the model
streamlit run scripts/dashboard.py    # 4. launch the dashboard
```

Note: `downloader.py` pulls 1-minute data, but the final model uses 5-minute
candles (60 days). Download them with:

```bash
python -c "import yfinance as yf; [yf.download(s+'.NS', period='60d', interval='5m', auto_adjust=True).to_csv(f'data/raw/{s}_5m.csv') for s in ['RELIANCE','TCS','HDFCBANK','INFY','ICICIBANK','SBIN','BAJFINANCE','WIPRO']]"
```

## Results

| Data | Accuracy | Notes |
|---|---|---|
| 1-min candles (about 30 days) | 79.5% | Misleading. The model predicted HOLD almost always (BUY/SELL precision about 0.06) |
| 5-min candles (60 days) | 42.8% | 3-class problem (random is about 33%); BUY/SELL precision about 0.32 |

The 5-minute model is the one used, because it actually predicts all three
classes. Overall accuracy is low, and the main limitation is the amount of
data (yfinance limits intraday history).

## Limitations

- Free yfinance data is delayed and limited to about 60 days of 5-minute candles
- The news-sentiment rules are heuristic and have not been backtested
- No transaction costs or slippage are modelled
- Signals are for demonstration only

## Roadmap

- [ ] More history via a broker API (Zerodha Kite / Upstox)
- [ ] Backtesting report with P&L and drawdown
- [ ] Risk management (stop loss, target, position size)
- [ ] Reversal-point markers on a live candlestick chart
- [ ] Market regime detection
- [ ] Telegram alerts

## Tech stack

Python, pandas, pandas-ta, XGBoost, scikit-learn, imbalanced-learn, Streamlit,
yfinance, TextBlob, feedparser