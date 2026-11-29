# Name: Bartosz Liberda
# Student Number: C00295791

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    # Calculates the 14-day Relative Strength Index (RSI).
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = -delta.clip(upper=0).rolling(window=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def engineer_features(
    df: pd.DataFrame,
    sentiment_df: pd.DataFrame | None = None,
    include_target: bool = True,
):
    # Calculates technical indicators (SMA, Volatility, RSI, MACD, Bollinger Bands), merges daily FinBERT sentiment scores, and optionally builds the binary target.
    data = df.copy()

    # Returns, Moving Averages & Volatility
    data["Return"] = data["Close"].pct_change()
    data["SMA_20"] = data["Close"].rolling(window=20).mean()
    data["SMA_50"] = data["Close"].rolling(window=50).mean()
    data["Volatility_20"] = data["Return"].rolling(window=20).std()

    # Momentum & Trend Oscillators
    data["RSI_14"] = compute_rsi(data["Close"], window=14)
    ema_12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = ema_12 - ema_26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Band Position (20-day, 2 std)
    bb_std = data["Close"].rolling(window=20).std()
    bb_upper = data["SMA_20"] + (2 * bb_std)
    bb_lower = data["SMA_20"] - (2 * bb_std)
    data["BB_Position"] = (data["Close"] - bb_lower) / (bb_upper - bb_lower)

    feature_cols = [
        "Return",
        "SMA_20",
        "SMA_50",
        "Volatility_20",
        "RSI_14",
        "MACD",
        "MACD_Signal",
        "BB_Position",
        "Volume",
    ]

    if sentiment_df is not None and not sentiment_df.empty:
        data = data.join(sentiment_df[["sentiment_score"]], how="left")
        data["sentiment_score"] = data["sentiment_score"].fillna(0.0)
        feature_cols.append("sentiment_score")

    if include_target:
        # Target: 1 if tomorrow's close > today's close, else 0
        # Drop last row because tomorrow's close is unknown
        data["Target"] = np.where(data["Close"].shift(-1) > data["Close"], 1, 0)
        data = data.iloc[:-1].dropna()
        return data[feature_cols], data["Target"]

    data = data.dropna()
    return data[feature_cols]


def transform_data(X_train, X_test, n_components: int = 6):
    # Applies Z-score normalization and PCA dimensionality reduction.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=min(n_components, X_train_scaled.shape[1]))
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    return X_train_pca, X_test_pca, scaler, pca
