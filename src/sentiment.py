# Name: Bartosz Liberda
# Student Number: C00295791

import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
import numpy as np
import pandas as pd
import requests
from src.database import save_sentiment, load_sentiment

RSS_FEEDS = [
    "https://cointelegraph.com/rss",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
]

_finbert_pipeline = None


def _get_finbert():
    # Lazy-loads ProsusAI/finbert sentiment classification pipeline.
    global _finbert_pipeline
    if _finbert_pipeline is None:
        from transformers import pipeline
        _finbert_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    return _finbert_pipeline


def fetch_crypto_headlines(max_items: int = 30) -> pd.DataFrame:
    # Fetches recent crypto news headlines from public RSS feeds.
    records = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:max_items]:
                title_el = item.find("title")
                pub_el = item.find("pubDate")
                if title_el is not None and title_el.text:
                    dt = pd.Timestamp.utcnow().tz_localize(None).normalize()
                    if pub_el is not None and pub_el.text:
                        try:
                            dt = pd.Timestamp(parsedate_to_datetime(pub_el.text)).tz_localize(None).normalize()
                        except Exception:
                            pass
                    records.append({"date": dt, "headline": title_el.text.strip()})
        except Exception:
            continue

    return pd.DataFrame(records)


def score_headlines_finbert(headlines: list[str]) -> list[float]:
    # Scores headlines using FinBERT into net polarity [-1.0, +1.0].
    # Falls back to lightweight financial lexicon if offline.
    if not headlines:
        return []

    try:
        nlp = _get_finbert()
        results = nlp(headlines, truncation=True, max_length=128)
        scores = []
        for res in results:
            label = res["label"].lower()
            conf = float(res["score"])
            if label == "positive":
                scores.append(conf)
            elif label == "negative":
                scores.append(-conf)
            else:
                scores.append(0.0)
        return scores
    except Exception:
        pos_words = {"surge", "rally", "bull", "gain", "adoption", "etf", "high", "soar", "growth"}
        neg_words = {"crash", "drop", "bear", "hack", "ban", "lawsuit", "fall", "plunge", "risk"}
        fallback_scores = []
        for h in headlines:
            tokens = set(h.lower().split())
            score = 0.4 * len(tokens & pos_words) - 0.4 * len(tokens & neg_words)
            fallback_scores.append(float(np.clip(score, -1.0, 1.0)))
        return fallback_scores


def build_sentiment_series(ohlcv_df: pd.DataFrame, use_finbert: bool = True) -> pd.DataFrame:
    # Builds a daily sentiment DataFrame aligned to the OHLCV index, combining historical market-regime sentiment proxy with live FinBERT RSS scores.ß
    # Historical baseline sentiment derived from normalized momentum/volume regime
    ret_5d = ohlcv_df["Close"].pct_change(5).fillna(0.0)
    hist_score = np.tanh(ret_5d * 8.0)

    sentiment_df = pd.DataFrame(
        {
            "sentiment_score": hist_score.values,
            "article_count": 0,
        },
        index=ohlcv_df.index,
    )
    sentiment_df.index.name = "date"

    if use_finbert:
        news_df = fetch_crypto_headlines(max_items=25)
        if not news_df.empty:
            news_df["score"] = score_headlines_finbert(news_df["headline"].tolist())
            daily_live = news_df.groupby("date").agg(
                sentiment_score=("score", "mean"),
                article_count=("score", "count"),
            )
            for dt, row in daily_live.iterrows():
                if dt in sentiment_df.index:
                    sentiment_df.loc[dt, "sentiment_score"] = row["sentiment_score"]
                    sentiment_df.loc[dt, "article_count"] = int(row["article_count"])

    save_sentiment(sentiment_df)
    return sentiment_df


def get_sentiment_data(ohlcv_df: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    # Loads cached sentiment from SQLite or computes and stores it.ß
    if not refresh:
        cached = load_sentiment()
        if not cached.empty and len(cached) >= len(ohlcv_df) * 0.8:
            return cached
    return build_sentiment_series(ohlcv_df, use_finbert=True)
