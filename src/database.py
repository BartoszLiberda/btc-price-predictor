# Name: Bartosz Liberda
# Student Number: C00295791

import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("../data/btc_pipeline.db")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    # Returns a connection to the local SQLite database.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def init_db(db_path: Path = DB_PATH) -> None:
    # Initializes database tables for sentiment scores and paper-trading logs.
    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sentiment (
                date TEXT PRIMARY KEY,
                sentiment_score REAL,
                article_count INTEGER
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trade_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                price REAL NOT NULL,
                quantity REAL NOT NULL,
                predicted_prob REAL,
                mode TEXT NOT NULL
            )
        """)
        conn.commit()


def save_ohlcv(df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    # Saves historical OHLCV DataFrame to SQLite.
    with get_connection(db_path) as conn:
        df.to_sql("ohlcv", conn, if_exists="replace", index=True, index_label="Date")


def load_ohlcv(db_path: Path = DB_PATH) -> pd.DataFrame:
    # Loads historical OHLCV data from SQLite.
    with get_connection(db_path) as conn:
        df = pd.read_sql("SELECT * FROM ohlcv", conn, parse_dates=["Date"], index_col="Date")
    return df


def save_sentiment(sentiment_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    # Saves daily FinBERT sentiment scores to SQLite.
    init_db(db_path)
    with get_connection(db_path) as conn:
        sentiment_df.to_sql("sentiment", conn, if_exists="replace", index=True, index_label="date")


def load_sentiment(db_path: Path = DB_PATH) -> pd.DataFrame:
    # Loads daily FinBERT sentiment scores from SQLite.
    init_db(db_path)
    with get_connection(db_path) as conn:
        try:
            df = pd.read_sql("SELECT * FROM sentiment", conn, parse_dates=["date"], index_col="date")
            return df
        except Exception:
            return pd.DataFrame(columns=["sentiment_score", "article_count"])


def log_trade(
    symbol: str,
    action: str,
    price: float,
    quantity: float,
    predicted_prob: float,
    mode: str = "SIMULATED",
    db_path: Path = DB_PATH,
) -> None:
    # Logs a simulated or testnet trade to SQLite.
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO trade_logs (timestamp, symbol, action, price, quantity, predicted_prob, mode)
            VALUES (datetime('now'), ?, ?, ?, ?, ?, ?)
            """,
            (symbol, action, price, quantity, predicted_prob, mode),
        )
        conn.commit()


def load_trade_logs(db_path: Path = DB_PATH) -> pd.DataFrame:
    # Retrieves all logged paper trades from SQLite.
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql("SELECT * FROM trade_logs ORDER BY id DESC", conn)
