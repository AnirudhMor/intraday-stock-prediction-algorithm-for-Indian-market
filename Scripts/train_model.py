# scripts/train_model.py

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

FEATURES_DIR = "data/features/"
MODELS_DIR   = "data/models/"
os.makedirs(MODELS_DIR, exist_ok=True)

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


def load_all_stocks():
    stocks = [
        "RELIANCE","TCS","HDFCBANK",
        "INFY","ICICIBANK","SBIN",
        "BAJFINANCE","WIPRO"
    ]
    frames = []
    for s in stocks:
        path = f"{FEATURES_DIR}{s}_features.csv"
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0)
            df["stock"] = s
            frames.append(df)
            print(f"  Loaded {s}: {len(df)} rows")
    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total: {len(combined):,} rows")
    return combined


def prepare_data(df):
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df["label_num"].copy()

    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]

    dist = y.value_counts().sort_index()
    print(f"  Labels — SELL:{dist.get(-1,0):,}  HOLD:{dist.get(0,0):,}  BUY:{dist.get(1,0):,}")

    # Time-aware split — never shuffle time series
    split   = int(len(X) * 0.80)
    X_train = X.iloc[:split]
    X_test  = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test  = y.iloc[split:]

    # Scale
    scaler  = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=available)
    X_test  = pd.DataFrame(scaler.transform(X_test),      columns=available)

    # SMOTE — only upsample minority classes to 50% of HOLD
    print("  Applying SMOTE...")
    hold_count = dist.get(0, 0)
    target     = max(int(hold_count * 0.5), dist.get(-1, 0), dist.get(1, 0))
    sm = SMOTE(random_state=42, k_neighbors=3, sampling_strategy={
        -1: target,
        1:  target
    })
    X_train_b, y_train_b = sm.fit_resample(X_train, y_train)
    dist2 = pd.Series(y_train_b).value_counts().sort_index()
    print(f"  After SMOTE — SELL:{dist2.get(-1,0):,}  HOLD:{dist2.get(0,0):,}  BUY:{dist2.get(1,0):,}")

    return X_train_b, X_test, y_train_b, y_test, scaler, available


def train_xgboost(X_train, y_train, X_test, y_test):
    print("\nTraining XGBoost...")

    label_map = {-1: 0, 0: 1, 1: 2}
    y_tr = y_train.map(label_map)
    y_te = y_test.map(label_map)

    model = XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        use_label_encoder=False,
        eval_metric="mlogloss",
        early_stopping_rounds=40,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train, y_tr,
        eval_set=[(X_test, y_te)],
        verbose=False
    )

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_te, y_pred)

    print(f"\n  Accuracy: {acc*100:.1f}%")
    print("\n  Classification report:")
    print(classification_report(y_te, y_pred, target_names=["SELL","HOLD","BUY"]))

    # Top features
    feat_imp = pd.Series(
        model.feature_importances_,
        index=X_train.columns
    ).sort_values(ascending=False)
    print("  Top 10 features:")
    print(feat_imp.head(10).to_string())

    return model, acc, label_map


def main():
    print("="*50)
    print("WEEK 3 — MODEL TRAINING")
    print("="*50)

    print("\nLoading data...")
    df = load_all_stocks()

    print("\nPreparing data...")
    X_train, X_test, y_train, y_test, scaler, features = prepare_data(df)

    xgb_model, xgb_acc, label_map = train_xgboost(
        X_train, y_train, X_test, y_test
    )

    # Save
    joblib.dump(xgb_model, f"{MODELS_DIR}xgboost_model.pkl")
    joblib.dump(scaler,    f"{MODELS_DIR}scaler.pkl")
    joblib.dump(features,  f"{MODELS_DIR}feature_cols.pkl")
    joblib.dump(label_map, f"{MODELS_DIR}label_map.pkl")

    print(f"\n{'='*50}")
    print(f"DONE — XGBoost accuracy: {xgb_acc*100:.1f}%")
    print(f"Model saved to data/models/")
    print(f"Ready for Week 4 dashboard!")


if __name__ == "__main__":
    main()