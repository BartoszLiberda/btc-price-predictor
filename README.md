# Bitcoin Price Predictor (Data Science Portfolio)

Predicting financial market movements is one of the most challenging and data-dense problems in computational finance. This project aims to bridge traditional quantitative technical analysis with Natural Language Processing (NLP).

The core objective is to design, train, and deploy an end-to-end data pipeline that ingests historical market data and real-time textual sentiment data to predict short-term Bitcoin (BTC/USD) price direction using machine learning.

## Tech Stack
- **Language:** Python 3.10+
- **Data & Storage:** `pandas`, `numpy`, and built-in `sqlite3` for reproducible local persistence
- **Machine Learning & Validation:** `scikit-learn` (scaling, PCA, Logistic Regression baseline, `TimeSeriesSplit`), `xgboost`, and `lightgbm`
- **Market Data & Execution:** `yfinance` (daily BTC/USD OHLCV candles), `ccxt` (Binance Testnet integration and simulated paper-trade logging)
- **NLP & Sentiment:** `transformers` (`ProsusAI/finbert`) and `torch` applied to financial news feeds
- **Visualization & Notebooks:** `matplotlib` and Jupyter Notebooks

## Setup & Installation

### 1. Clone this repository
```bash
git clone https://github.com/BartoszLiberda/btc-price-predictor.git
```

### 2. Navigate to the project directory
```bash
cd btc-price-predictor
```

### 3. Create a virtual enviroment and install required packages
```bash
python -m venv venv
source venv/bin/activate    # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Portfolio

1. **Execute the main notebook**: Open `notebooks/Final_Portfolio.ipynb` using your venv kernel and run all cells to populate `data/btc_pipeline.db`, run cross-validation and holdout evaluations, and render charts.

2. **Test the paper-trading module (optional)**: Run `python3 -m src.trader` from the project root to generate a thresholded signal (`BUY` / `SELL` / `HOLD`) and record an entry in `trade_logs`. (Set `BINANCE_TESTNET_API_KEY` and `BINANCE_TESTNET_SECRET` in your environment if connecting to Binance Testnet; otherwise paper trades are logged locally in SQLite.)