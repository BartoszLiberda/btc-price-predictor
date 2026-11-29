# Name: Bartosz Liberda
# Student Number: C00295791

import os
import ccxt
from sklearn.preprocessing import StandardScaler
from src.data_loader import fetch_btc_data
from src.sentiment import get_sentiment_data
from src.features import engineer_features
from src.models import train_lightgbm
from src.database import log_trade, load_trade_logs


def get_binance_testnet_client():
    # Initializes a CCXT Binance client configured for Sandbox/Testnet mode.
    exchange = ccxt.binance({
        "apiKey": os.getenv("BINANCE_TESTNET_API_KEY", ""),
        "secret": os.getenv("BINANCE_TESTNET_SECRET", ""),
        "enableRateLimit": True,
    })
    exchange.set_sandbox_mode(True)
    return exchange


def run_paper_trade_cycle(symbol: str = "BTC/USDT", quantity: float = 0.005, buy_threshold: float = 0.55):
    # Trains the classifier on latest cached data + FinBERT sentiment, predicts next-day direction on the latest candle, executes a Testnet/simulated order, and logs to SQLite.
    df_ohlcv = fetch_btc_data(use_cache=False)
    sentiment_df = get_sentiment_data(df_ohlcv, refresh=True)

    X_train, y_train = engineer_features(df_ohlcv, sentiment_df, include_target=True)
    X_latest = engineer_features(df_ohlcv, sentiment_df, include_target=False).iloc[[-1]]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_latest_scaled = scaler.transform(X_latest)

    model = train_lightgbm(X_train_scaled, y_train)
    prob_up = float(model.predict_proba(X_latest_scaled)[0, 1])
    latest_price = float(df_ohlcv["Close"].iloc[-1])

    if prob_up >= buy_threshold:
        action = "BUY"
    elif prob_up <= (1 - buy_threshold):
        action = "SELL"
    else:
        action = "HOLD"

    mode = "SIMULATED_PAPER"
    api_key = os.getenv("BINANCE_TESTNET_API_KEY", "")

    if action in {"BUY", "SELL"} and api_key:
        try:
            exchange = get_binance_testnet_client()
            exchange.create_market_order(symbol, action.lower(), quantity)
            mode = "BINANCE_TESTNET"
        except Exception as e:
            print(f"[Warning] Binance Testnet order fallback to local simulation: {e}")

    log_trade(
        symbol=symbol,
        action=action,
        price=latest_price,
        quantity=quantity if action != "HOLD" else 0.0,
        predicted_prob=prob_up,
        mode=mode,
    )

    print(f"Latest BTC Close : ${latest_price:,.2f}")
    print(f"Predicted P(Up)  : {prob_up * 100:.2f}%")
    print(f"Trade Decision   : {action} ({mode})")
    return load_trade_logs().head(5)


if __name__ == "__main__":
    logs = run_paper_trade_cycle()
    print("Recent SQLite Trade Logs:")
    print(logs)
