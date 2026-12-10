# scripts/sentiment.py

import feedparser
import requests
from textblob import TextBlob
from datetime import datetime, timedelta
import pytz

IST = pytz.timezone("Asia/Kolkata")

# Google News RSS feeds for each stock
STOCK_NEWS_URLS = {
    "RELIANCE":   "https://news.google.com/rss/search?q=Reliance+Industries+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "TCS":        "https://news.google.com/rss/search?q=TCS+Tata+Consultancy+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "HDFCBANK":   "https://news.google.com/rss/search?q=HDFC+Bank+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "INFY":       "https://news.google.com/rss/search?q=Infosys+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "ICICIBANK":  "https://news.google.com/rss/search?q=ICICI+Bank+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "SBIN":       "https://news.google.com/rss/search?q=SBI+State+Bank+India+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "BAJFINANCE": "https://news.google.com/rss/search?q=Bajaj+Finance+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "WIPRO":      "https://news.google.com/rss/search?q=Wipro+stock+NSE&hl=en-IN&gl=IN&ceid=IN:en",
}


def fetch_news(stock: str, max_articles: int = 5) -> list:
    """Fetch latest news headlines for a stock from Google News RSS."""
    url = STOCK_NEWS_URLS.get(stock)
    if not url:
        return []

    try:
        feed     = feedparser.parse(url)
        articles = []
        cutoff   = datetime.now(IST) - timedelta(hours=24)

        for entry in feed.entries[:max_articles]:
            articles.append({
                "title":   entry.get("title", ""),
                "summary": entry.get("summary", ""),
                "link":    entry.get("link", ""),
                "time":    entry.get("published", "")
            })
        return articles

    except Exception as e:
        print(f"  News fetch failed for {stock}: {e}")
        return []


def score_sentiment(text: str) -> float:
    """
    Score sentiment of a text using TextBlob.
    Returns a float from -1.0 (very negative) to +1.0 (very positive).
    """
    if not text:
        return 0.0
    blob = TextBlob(text)
    return round(blob.sentiment.polarity, 3)


def get_stock_sentiment(stock: str) -> dict:
    """
    Get combined sentiment score for a stock from recent news.
    Returns dict with score, label, and top headlines.
    """
    articles = fetch_news(stock)

    if not articles:
        return {
            "score":     0.0,
            "label":     "Neutral",
            "headlines": [],
            "article_count": 0
        }

    scores    = []
    headlines = []

    for a in articles:
        text  = a["title"] + " " + a["summary"]
        score = score_sentiment(text)
        scores.append(score)
        headlines.append({
            "title": a["title"],
            "score": score,
            "link":  a["link"]
        })

    avg_score = round(sum(scores) / len(scores), 3) if scores else 0.0

    if avg_score >= 0.15:
        label = "Positive"
    elif avg_score <= -0.15:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "score":         avg_score,
        "label":         label,
        "headlines":     headlines,
        "article_count": len(articles)
    }


def combine_signal_with_sentiment(
    model_signal: str,
    model_confidence: float,
    sentiment: dict
) -> tuple:
    """
    Combine model signal with news sentiment to produce enhanced signal.

    Rules:
    - Strong positive news (+0.3 to +1.0) + HOLD → upgrade to BUY
    - Strong negative news (-0.3 to -1.0) + HOLD → upgrade to SELL
    - News confirms model signal → boost confidence by 10%
    - News contradicts model signal → reduce confidence by 10%
    - Neutral news → no change
    """
    score          = sentiment["score"]
    label          = sentiment["label"]
    final_signal   = model_signal
    final_conf     = model_confidence
    reason         = ""

    if label == "Positive":
        if model_signal == "HOLD" and score >= 0.3:
            final_signal = "BUY"
            final_conf   = min(final_conf + 10, 95)
            reason       = f"Upgraded HOLD→BUY on positive news (score {score})"
        elif model_signal == "BUY":
            final_conf   = min(final_conf + 10, 95)
            reason       = f"BUY confirmed by positive news (score {score})"
        elif model_signal == "SELL":
            final_conf   = max(final_conf - 10, 10)
            reason       = f"SELL weakened by positive news (score {score})"

    elif label == "Negative":
        if model_signal == "HOLD" and score <= -0.3:
            final_signal = "SELL"
            final_conf   = min(final_conf + 10, 95)
            reason       = f"Upgraded HOLD→SELL on negative news (score {score})"
        elif model_signal == "SELL":
            final_conf   = min(final_conf + 10, 95)
            reason       = f"SELL confirmed by negative news (score {score})"
        elif model_signal == "BUY":
            final_conf   = max(final_conf - 10, 10)
            reason       = f"BUY weakened by negative news (score {score})"

    return final_signal, round(final_conf, 1), reason


# Test it directly
if __name__ == "__main__":
    stocks = ["RELIANCE", "TCS", "HDFCBANK", "INFY"]

    for stock in stocks:
        print(f"\n{'='*40}")
        print(f"{stock}")
        print(f"{'='*40}")

        result = get_stock_sentiment(stock)
        print(f"  Sentiment score : {result['score']}")
        print(f"  Sentiment label : {result['label']}")
        print(f"  Articles found  : {result['article_count']}")
        print(f"  Top headlines:")
        for h in result["headlines"][:3]:
            print(f"    [{h['score']:+.2f}] {h['title'][:70]}")

        # Test combining with model signal
        test_signal = "HOLD"
        test_conf   = 45.0
        final_sig, final_conf, reason = combine_signal_with_sentiment(
            test_signal, test_conf, result
        )
        print(f"\n  Model signal    : {test_signal} ({test_conf}%)")
        print(f"  Enhanced signal : {final_sig} ({final_conf}%)")
        if reason:
            print(f"  Reason          : {reason}")