"""Étude d'événement (sujet I.3) — méthode de MacKinlay (1997), « Event studies in economics and finance ».

Notation (données HORAIRES) :
    r_{c,t} : log-rendement de la crypto c en dollars sur l'heure qui se termine en t
    r_{m,t} : log-rendement du « marché » = BTC/USDT
Modèle de marché, estimé sur la fenêtre calme [tau - 30 j, tau - 72 h] :
    r_{c,t} = alpha_c + beta_c r_{m,t} + eps_{c,t}
Rendement anormal et rendement anormal cumulé :
    AR_{c,t} = r_{c,t} - alpha_hat - beta_hat r_{m,t}
    CAR_c(t1, t2) = sum_{t = t1}^{t2} AR_{c,t}
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

X_LIST = [6, 12, 24, 48, 60, 72]


def coin_usd_returns(k_coin_btc: pd.DataFrame, k_btc_usdt: pd.DataFrame) -> pd.DataFrame:
    """Rendements horaires indexés par l'heure de CLÔTURE.

    La crypto est cotée en BTC : son prix en dollars est P^{USD} = P^{BTC} x P(BTC/USDT),
    donc log-rendement en dollars = log-rendement en BTC + log-rendement du BTC.
    """
    c = np.log(k_coin_btc["close"])
    m = np.log(k_btc_usdt["close"])
    df = pd.DataFrame({"r_btc_pair": c.diff(), "r_m": m.diff()}).dropna()
    df["r_c"] = df["r_btc_pair"] + df["r_m"]
    df.index = df.index + pd.Timedelta(hours=1)        # open_time -> close_time
    vol = np.log1p(k_coin_btc["volume"])
    vol.index = vol.index + pd.Timedelta(hours=1)
    df["log_vol"] = vol.reindex(df.index)
    return df


def market_model(df: pd.DataFrame, tau: pd.Timestamp, est_start_days=30, est_end_hours=72) -> dict:
    """MCO de r_c sur r_m dans la fenêtre d'estimation. Renvoie alpha, beta, sigma et R²."""
    th = tau.floor("h")
    est = df[(df.index > th - pd.Timedelta(days=est_start_days)) & (df.index <= th - pd.Timedelta(hours=est_end_hours))]
    if len(est) < 24 * 10:
        raise ValueError("fenêtre d'estimation trop courte")
    X = np.c_[np.ones(len(est)), est["r_m"].values]
    coef, *_ = np.linalg.lstsq(X, est["r_c"].values, rcond=None)
    resid = est["r_c"].values - X @ coef
    r2 = 1 - resid.var() / est["r_c"].var()
    return {"alpha": coef[0], "beta": coef[1], "sigma": resid.std(ddof=2), "R2": r2, "n_est": len(est),
            "mu_logvol": est["log_vol"].mean(), "sd_logvol": est["log_vol"].std()}


def abnormal(df: pd.DataFrame, mm: dict, tau: pd.Timestamp, before_h=72, after_h=3) -> pd.DataFrame:
    """AR_t et z^V_t autour de tau, indexés en « heures relatives » k = (t - tau)/1h."""
    th = tau.floor("h")
    w = df[(df.index > th - pd.Timedelta(hours=before_h + 1)) & (df.index <= th + pd.Timedelta(hours=after_h))].copy()
    w["AR"] = w["r_c"] - mm["alpha"] - mm["beta"] * w["r_m"]
    w["zV"] = (w["log_vol"] - mm["mu_logvol"]) / mm["sd_logvol"]
    w["k"] = ((w.index - th) / pd.Timedelta(hours=1)).astype(int)    # -1 = heure qui se termine 1 h avant tau
    return w.set_index("k")


def car(ar: pd.Series, x: int) -> float:
    """CAR(tau - x h, tau - 1 h) = somme des AR des heures k = -x, …, -1 (connues à tau - 1 h)."""
    return float(ar.loc[-x:-1].sum())


def test_car(cars: pd.Series) -> dict:
    """H0 : E[CAR] = 0. Student (suppose ~normalité ou N grand) et Wilcoxon (rangs signés, sans normalité)."""
    cars = cars.dropna()
    t = stats.ttest_1samp(cars, 0.0)
    w = stats.wilcoxon(cars) if len(cars) > 5 else None
    return {"N": len(cars), "CAR moyen": cars.mean(), "CAR médian": cars.median(),
            "t": t.statistic, "p Student": t.pvalue,
            "W": w.statistic if w else np.nan, "p Wilcoxon": w.pvalue if w else np.nan,
            "part > 0": (cars > 0).mean()}


def anatomy(k1m: pd.DataFrame, tau: pd.Timestamp, horizon_min: int = 60) -> dict:
    """Anatomie à la minute : gain max, temps jusqu'au pic, demi-vie du dump.

    P0 = prix de clôture de la minute qui précède tau.
    gain max = max(high sur [tau, tau + 60 min]) / P0 - 1
    demi-vie = minutes entre le pic et le 1er instant où le prix redescend sous P0 + (P_pic - P0)/2
    """
    t0 = tau.floor("min")
    before = k1m.loc[: t0 - pd.Timedelta(minutes=1)]
    after = k1m.loc[t0: t0 + pd.Timedelta(minutes=horizon_min)]
    if before.empty or after.empty:
        return {}
    p0 = before["close"].iloc[-1]
    t_peak = after["high"].idxmax()
    p_peak = after["high"].max()
    half = p0 + (p_peak - p0) / 2
    post = after.loc[t_peak:]
    below = post[post["close"] <= half]
    return {"P0": p0, "gain_max_%": 100 * (p_peak / p0 - 1),
            "minutes_jusqu_au_pic": (t_peak - t0).total_seconds() / 60,
            "demi_vie_dump_min": (below.index[0] - t_peak).total_seconds() / 60 if len(below) else np.nan,
            "rendement_60min_%": 100 * (after["close"].iloc[-1] / p0 - 1)}
