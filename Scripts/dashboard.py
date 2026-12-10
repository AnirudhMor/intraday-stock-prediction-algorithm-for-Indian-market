# scripts/dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yfinance as yf
import time
import os
import sys
from datetime import datetime
import pytz

sys.path.append("scripts")
from sentiment import get_stock_sentiment, combine_signal_with_sentiment

st.set_page_config(
    page_title="Stock Algo — Live Signals",
    page_icon="📈",
    layout="wide"
)

MODELS_DIR   = "data/models/"
IST          = pytz.timezone("Asia/Kolkata")
REFRESH_SECS = 300

STOCKS = {
    "RELIANCE":  "RELIANCE.NS",
    "TCS":       "TCS.NS",
    "HDFCBANK":  "HDFCBANK.NS",
    "INFY":      "INFY.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN":      "SBIN.NS",
    "BAJFINANCE":"BAJFINANCE.NS",
    "WIPRO":     "WIPRO.NS",
}

FEATURE_COLS = [
    "rsi", "macd", "macd_signal", "macd_hist",
    "bb_width", "bb_pct", "atr",
    "stoch_k", "stoch_d", "adx", "cci",
    "price_vs_vwap", "price_vs_ema9", "price_vs_ema21",
    "ema_cross", "vol_ratio",
    "candle_body", "candle_range", "upper_shadow", "lower_shadow",
    "return_1", "return_3", "return_5",
    "pat_doji", "pat_hammer", "pat_shooting_star",
    "pat_bull_engulf", "pat_bear_engulf", "pat_pin_bar"
]


@st.cache_resource
def load_model():
    model    = joblib.load(f"{MODELS_DIR}xgboost_model.pkl")
    scaler   = joblib.load(f"{MODELS_DIR}scaler.pkl")
    features = joblib.load(f"{MODELS_DIR}feature_cols.pkl")
    return model, scaler, features


def compute_features(df):
    import pandas_ta as ta

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [c.lower() for c in df.columns]
    df = df[["open","high","low","close","volume"]].copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()

    df["rsi"]         = ta.rsi(df["close"], length=14)
    macd              = ta.macd(df["close"], fast=12, slow=26, signal=9)
    df["macd"]        = macd.iloc[:,0]
    df["macd_signal"] = macd.iloc[:,1]
    df["macd_hist"]   = macd.iloc[:,2]

    bb              = ta.bbands(df["close"], length=20, std=2)
    bb_cols         = bb.columns.tolist()
    df["bb_upper"]  = bb[bb_cols[2]]
    df["bb_mid"]    = bb[bb_cols[1]]
    df["bb_lower"]  = bb[bb_cols[0]]
    df["bb_width"]  = (df["bb_upper"]-df["bb_lower"])/df["bb_mid"]
    df["bb_pct"]    = (df["close"]-df["bb_lower"])/(df["bb_upper"]-df["bb_lower"])

    df["atr"]       = ta.atr(df["high"],df["low"],df["close"],length=14)

    stoch           = ta.stoch(df["high"],df["low"],df["close"])
    df["stoch_k"]   = stoch.iloc[:,0]
    df["stoch_d"]   = stoch.iloc[:,1]

    adx             = ta.adx(df["high"],df["low"],df["close"],length=14)
    df["adx"]       = adx.iloc[:,0]
    df["adx_pos"]   = adx.iloc[:,1]
    df["adx_neg"]   = adx.iloc[:,2]

    df["cci"]       = ta.cci(df["high"],df["low"],df["close"],length=20)
    df["ema_9"]     = ta.ema(df["close"],length=9)
    df["ema_21"]    = ta.ema(df["close"],length=21)
    df["sma_20"]    = ta.sma(df["close"],length=20)
    df["vwap"]      = ta.vwap(df["high"],df["low"],df["close"],df["volume"])

    df["price_vs_vwap"]  = (df["close"]-df["vwap"])/df["vwap"]
    df["price_vs_ema9"]  = (df["close"]-df["ema_9"])/df["ema_9"]
    df["price_vs_ema21"] = (df["close"]-df["ema_21"])/df["ema_21"]
    df["ema_cross"]      = np.where(df["ema_9"]>df["ema_21"],1,-1)

    df["vol_sma20"]  = ta.sma(df["volume"],length=20)
    df["vol_ratio"]  = df["volume"]/df["vol_sma20"]

    df["candle_body"]  = (df["close"]-df["open"])/df["open"]
    df["candle_range"] = (df["high"]-df["low"])/df["open"]
    df["upper_shadow"] = (df["high"]-df[["open","close"]].max(axis=1))/df["open"]
    df["lower_shadow"] = (df[["open","close"]].min(axis=1)-df["low"])/df["open"]

    df["return_1"] = df["close"].pct_change(1)
    df["return_3"] = df["close"].pct_change(3)
    df["return_5"] = df["close"].pct_change(5)

    body         = abs(df["close"]-df["open"])
    rng          = df["high"]-df["low"]
    upper_shadow = df["high"]-df[["open","close"]].max(axis=1)
    lower_shadow = df[["open","close"]].min(axis=1)-df["low"]

    df["pat_doji"]          = ((body/rng.replace(0,np.nan))<0.1).astype(int)
    df["pat_hammer"]        = ((lower_shadow>2*body)&(upper_shadow<body)&(df["close"]>df["open"])).astype(int)
    df["pat_shooting_star"] = ((upper_shadow>2*body)&(lower_shadow<body)&(df["close"]<df["open"])).astype(int)
    df["pat_bull_engulf"]   = ((df["close"]>df["open"])&(df["close"].shift(1)<df["open"].shift(1))&(df["close"]>df["open"].shift(1))&(df["open"]<df["close"].shift(1))).astype(int)
    df["pat_bear_engulf"]   = ((df["close"]<df["open"])&(df["close"].shift(1)>df["open"].shift(1))&(df["close"]<df["open"].shift(1))&(df["open"]>df["close"].shift(1))).astype(int)
    df["pat_pin_bar"]       = ((rng>0)&(body/rng.replace(0,np.nan)<0.25)&((lower_shadow>0.6*rng)|(upper_shadow>0.6*rng))).astype(int)

    return df


def get_signal(symbol_ns, model, scaler, features):
    try:
        df = yf.download(symbol_ns, period="60d", interval="5m",
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 30:
            return None, None, None, None

        df = compute_features(df)
        df = df.dropna(subset=features)
        if df.empty:
            return None, None, None, None

        latest     = df[features].iloc[[-1]]
        scaled     = scaler.transform(latest)
        pred       = model.predict(scaled)[0]
        proba      = model.predict_proba(scaled)[0]
        confidence = round(float(max(proba)) * 100, 1)

        label_map = {0:"SELL", 1:"HOLD", 2:"BUY"}
        signal    = label_map.get(pred, "HOLD")
        price     = round(float(df["close"].iloc[-1]), 2)
        change    = round(float(df["return_1"].iloc[-1]) * 100, 2)

        return signal, confidence, price, change

    except Exception as e:
        print(f"ERROR in get_signal for {symbol_ns}: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None


def signal_color(signal):
    return {
        "BUY":  "#1D9E75",
        "SELL": "#E24B4A",
        "HOLD": "#888780"
    }.get(signal, "#888780")


def sentiment_color(label):
    return {
        "Positive": "#1D9E75",
        "Negative": "#E24B4A",
        "Neutral":  "#888780"
    }.get(label, "#888780")


def main():
    st.markdown("""
        <style>
        .signal-box {
            padding: 16px; border-radius: 12px;
            border: 0.5px solid rgba(0,0,0,0.1);
            margin-bottom: 12px;
        }
        </style>
    """, unsafe_allow_html=True)

    # Header
    col1, col2 = st.columns([3,1])
    with col1:
        st.title("📈 Stock Algo — Live Signals")
        st.caption("NSE · 5-min candles · News sentiment · Auto-refreshes every 5 minutes")
    with col2:
        now = datetime.now(IST).strftime("%H:%M:%S IST")
        st.metric("Current time", now)

    st.divider()

    # Load model
    try:
        model, scaler, features = load_model()
    except Exception as e:
        st.error(f"Model not found! Run train_model.py first. Error: {e}")
        return

    # Stock selector
    selected = st.multiselect(
        "Select stocks to monitor",
        options=list(STOCKS.keys()),
        default=list(STOCKS.keys())
    )

    if not selected:
        st.warning("Select at least one stock above.")
        return

    st.subheader("Live signals")

    if "log" not in st.session_state:
        st.session_state.log = []

    # Fetch signals + sentiment for all selected stocks
    results = []
    with st.spinner("Fetching latest data and news..."):
        for name in selected:
            signal, conf, price, change = get_signal(
                STOCKS[name], model, scaler, features
            )

            # Get news sentiment
            sentiment = get_stock_sentiment(name)

            # Combine model signal with sentiment
            if signal and conf:
                final_signal, final_conf, reason = combine_signal_with_sentiment(
                    signal, conf, sentiment
                )
            else:
                final_signal = signal
                final_conf   = conf
                reason       = ""

            results.append({
                "stock":      name,
                "signal":     final_signal,
                "confidence": final_conf,
                "price":      price,
                "change":     change,
                "sentiment":  sentiment,
                "reason":     reason,
                "og_signal":  signal
            })

            if final_signal and final_signal != "HOLD":
                st.session_state.log.append({
                    "time":       datetime.now(IST).strftime("%H:%M:%S"),
                    "stock":      name,
                    "signal":     final_signal,
                    "price":      price,
                    "confidence": final_conf,
                    "sentiment":  sentiment["label"]
                })

    # Display signal cards — 4 per row
    cols = st.columns(4)
    for i, r in enumerate(results):
        with cols[i % 4]:
            sig   = r["signal"]   or "—"
            price = r["price"]    or 0
            conf  = r["confidence"] or 0
            chg   = r["change"]   or 0
            color = signal_color(sig)
            sent  = r["sentiment"]
            sc    = sentiment_color(sent["label"])

            st.markdown(f"""
            <div class="signal-box" style="border-color:{color}">
                <div style="display:flex;justify-content:space-between;align-items:center">
                    <strong style="font-size:15px">{r['stock']}</strong>
                    <span style="background:{color};color:white;padding:3px 10px;
                          border-radius:20px;font-size:12px;font-weight:500">{sig}</span>
                </div>
                <div style="font-size:20px;font-weight:500;margin:8px 0">
                    &#8377;{price:,.2f}
                    <span style="font-size:13px;color:{'#1D9E75' if chg>=0 else '#E24B4A'}">
                        {'&#9650;' if chg>=0 else '&#9660;'} {abs(chg):.2f}%
                    </span>
                </div>
                <div style="font-size:12px;color:#888;margin-bottom:4px">
                    Confidence: {conf}%
                </div>
                <div style="height:4px;background:#eee;border-radius:2px;margin-bottom:10px">
                    <div style="height:100%;width:{conf}%;background:{color};border-radius:2px"></div>
                </div>
                <div style="font-size:11px;border-top:1px solid #eee;padding-top:8px;color:#888">
                    News: <span style="color:{sc};font-weight:500">{sent['label']} ({sent['score']:+.2f})</span>
                    &nbsp;·&nbsp; {sent['article_count']} articles
                    {f'<br><span style="color:#aaa;font-size:10px">{r["reason"]}</span>' if r.get('reason') else '&nbsp;'}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Summary stats
    buy_count  = sum(1 for r in results if r["signal"] == "BUY")
    sell_count = sum(1 for r in results if r["signal"] == "SELL")
    hold_count = sum(1 for r in results if r["signal"] == "HOLD")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BUY signals",      buy_count)
    c2.metric("SELL signals",     sell_count)
    c3.metric("HOLD signals",     hold_count)
    c4.metric("Stocks monitored", len(selected))

    # Top headlines section
    st.subheader("Latest news")
    news_cols = st.columns(2)
    for i, r in enumerate(results[:4]):
        with news_cols[i % 2]:
            sent = r["sentiment"]
            st.markdown(f"**{r['stock']}** — {sent['label']}")
            for h in sent["headlines"][:2]:
                sc = sentiment_color("Positive" if h["score"] > 0.1 else "Negative" if h["score"] < -0.1 else "Neutral")
                st.markdown(
                    f'<span style="color:{sc}">●</span> '
                    f'<a href="{h["link"]}" target="_blank" style="font-size:12px;color:inherit">'
                    f'{h["title"][:80]}...</a>',
                    unsafe_allow_html=True
                )
            st.markdown("---")

    # Signal log
    if st.session_state.log:
        st.subheader("Signal log")
        log_df = pd.DataFrame(st.session_state.log[::-1])
        st.dataframe(log_df, use_container_width=True, hide_index=True)

    if st.button("Clear log"):
        st.session_state.log = []

    st.divider()
    st.caption(f"Last updated: {datetime.now(IST).strftime('%H:%M:%S IST')} · Refreshing every 5 minutes")
    time.sleep(REFRESH_SECS)
    st.rerun()


if __name__ == "__main__":
    main()