# Name: Bartosz Liberda
# Student Number: C00295791

import yfinance as yf
import pandas as pd
from src.database import init_db, save_ohlcv, load_ohlcv, DB_PATH


def fetch_btc_data(
    start_date: str = "2022-01-01",
    end_date: str = "2026-11-28",
    use_cache: bool = False,
) -> pd.DataFrame:
    # Fetches historical OHLCV data for BTC-USD via yfinance and caches it in SQLite.
    init_db()

    if use_cache and DB_PATH.exists():
        try:
            cached = load_ohlcv()
            if not cached.empty:
                return cached
        except Exception:
            pass

    df = yf.download("BTC-USD", start=start_date, end=end_date, progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index).tz_localize(None)
    save_ohlcv(df)
    return df
