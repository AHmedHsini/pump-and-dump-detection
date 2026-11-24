"""DONNÉES SIMULÉES — uniquement pour tester le code sans internet.

⚠️ Ne jamais mettre de résultat obtenu avec ces données dans le rapport.
Activées seulement si la variable d'environnement PUMP_DEMO=1.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

DEMO = os.environ.get("PUMP_DEMO") == "1"


def fake_klines(symbol: str, start, end, tau=None, seed=None, interval="1h") -> pd.DataFrame:
    """Prix GARCH(1,1) + saisonnalité de 24 h ; si tau est donné, ajoute un pré-pump (puis pump et dump)."""
    f = "min" if interval == "1m" else "h"
    st, en = pd.Timestamp(start), pd.Timestamp(end)
    st = st.tz_localize("UTC") if st.tzinfo is None else st
    en = en.tz_localize("UTC") if en.tzinfo is None else en
    idx = pd.date_range(st.floor(f), en.floor(f), freq=f)
    rng = np.random.default_rng(seed if seed is not None else abs(hash(symbol)) % 2**32)
    n = len(idx)
    om, al, be = 0.02, 0.08, 0.9
    s2, r = np.empty(n), np.empty(n)
    s2[0] = om / (1 - al - be)
    for t in range(n):
        if t:
            s2[t] = om + al * r[t - 1] ** 2 + be * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * rng.standard_t(5) / np.sqrt(5 / 3)
    hour = np.asarray(idx.hour)
    r = r / 100 + 0.0005 * np.sin(2 * np.pi * hour / 24)
    logv = 10 + 0.3 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 0.4, n)
    if tau is not None:
        tau = pd.Timestamp(tau)
        hrs = np.asarray((tau - idx).total_seconds() / 3600)
        if f == "min":   # à la minute : pic en ~2 min puis dump rapide
            mins = -hrs * 60
            bump = np.where(mins >= 0, 0.9 * (mins / 2) * np.exp(1 - mins / 2), 0)
            close = 100 * np.exp(np.cumsum(r / 8)) * (1 + bump)
            return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                                 "volume": np.exp(logv) * (1 + 20 * bump), "quote_volume": np.exp(logv) * close,
                                 "n_trades": np.exp(logv) / 10, "taker_buy_base": np.exp(logv) / 2}, index=idx)
        pre = (hrs > 0) & (hrs <= 48)
        r[pre] += 0.002                       # achats d'initiés : dérive positive
        logv[pre] += 1.0 * (1 - hrs[pre] / 48)  # volume qui monte avant le pump
        at = np.argmin(np.abs(hrs))
        r[at] += 0.5; logv[at] += 3
        if at + 1 < n:
            r[at + 1] -= 0.45
    close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
                         "volume": np.exp(logv), "quote_volume": np.exp(logv) * close,
                         "n_trades": np.exp(logv) / 10, "taker_buy_base": np.exp(logv) / 2}, index=idx)


def get_klines(symbol, interval, start, end, tau=None):
    """Données réelles Binance ; données simulées seulement si PUMP_DEMO=1."""
    from .binance import load_klines
    try:
        return load_klines(symbol, interval, start, end)
    except Exception:
        if DEMO:
            return fake_klines(symbol, start, end, tau, interval=interval)
        raise
