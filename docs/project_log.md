# Project Log - Data Science Portfolio

### Week 1 (Oct 12 – Oct 18)
- Setup the enviroment
- Wrote a script using `yfinance` to get daily historical OHLCV data for Bitcoin (BTC-USD)
- Looked over the data to check for missing values and see the overall structure

### Week 2 (Oct 19 – Oct 25)
- Data prep and figuring out features
- Added technical indicators like daily returns, 20-day and 50-day moving averages and a rolling volatility metric
- Setup up the target variable as a simple binary outcome (1 if the price goes up the nect day & 0 if it drops)
- Tested out Z-score normalization to scale everything properly and rand Principal Component Analysis (PCA) to shrink down redundant features.

### Week 3 (Oct 26 – Nov 2)
- Built the actual models
- Used a sequential 80/20 train-split instead of a random one to avoid accidentally leaking future data into the training set
- Trained a basic Logistic Regression model as a baseline, and then got the XGBoost classifer to work
- Checked the acuracy scores and classificatio reports, organized into the modular `src/` directory structure, and finished the notebook and documents for the draft submission

### Week 4: (Nov 3 – Nov 9)
- Implemented `src/database.py` using SQLite (`data/btc_pipeline.db`) to persist OHLCV candles, sentiment scores, and trade logs locally.
- Upgraded `src/features.py` with 14-day RSI, MACD (12, 26, 9) + signal line, and 20-day Bollinger Band relative position.

### Week 5: (Nov 10 – Nov 16)
- Created `src/sentiment.py` to pull live crypto news headlines via RSS feeds and score them using Hugging Face's `ProsusAI/finbert` model.
- Aggregated daily net sentiment scores into SQLite and built historical sentiment alignment so NLP signals merge cleanly with technical indicators.

### Week 6: (Nov 17 – Nov 28)
- Added `LightGBM` (`src/models.py`) alongside XGBoost and Logistic Regression, replacing the single split with 5-fold `TimeSeriesSplit` cross-validation and generating comparison plots (`src/evaluate.py`).
- Built `src/trader.py` using `CCXT` (Binance Testnet / simulated fallback) to execute paper trades from live model predictions and log transactions to SQLite.
- Finalized documentation, references, code headers, and the complete portfolio notebook for submission.