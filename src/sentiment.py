"""Score de sentiment VADER des messages Telegram (bonus II.D).

VADER (Hutto & Gilbert, 2014) : dictionnaire de mots notés de -4 à +4 + règles
(majuscules, ponctuation « !!! », négations « not good », intensifieurs « very »).
Le score « compound » normalise la somme S des notes dans [-1, 1] :
    compound = S / sqrt(S^2 + alpha),   alpha = 15
"""
from __future__ import annotations

import pandas as pd

from . import config


def hourly_sentiment(freq: str = "h") -> pd.DataFrame:
    """Moyenne horaire du score compound et nombre de messages."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    p = config.DATA_PROCESSED / "telegram_sentiment.parquet"
    if p.exists():
        return pd.read_parquet(p)
    msg = pd.read_csv(config.DATA_RAW / "pred_pump_message.csv", sep="\t")
    msg["date"] = pd.to_datetime(msg["date"], utc=True)
    an = SentimentIntensityAnalyzer()
    msg["compound"] = msg["message"].astype(str).map(lambda t: an.polarity_scores(t)["compound"])
    out = msg.set_index("date").resample(freq).agg(sentiment=("compound", "mean"), n_messages=("compound", "size"))
    out.to_parquet(p)
    return out
