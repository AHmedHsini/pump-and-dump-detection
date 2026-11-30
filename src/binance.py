"""Chandeliers (klines) Binance : téléchargement et lecture.

Source publique, sans clé API : https://data.binance.vision
  .../data/spot/monthly/klines/{SYMBOL}/{INTERVAL}/{SYMBOL}-{INTERVAL}-{YYYY}-{MM}.zip

Colonnes d'un fichier : open_time, open, high, low, close, volume, close_time,
quote_volume, n_trades, taker_buy_base, taker_buy_quote, ignore.
Attention : depuis 2025 les temps des fichiers spot sont en MICROsecondes (avant : ms).
"""
from __future__ import annotations

import io
import os
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import config

BASE = "https://data.binance.vision/data/spot/monthly/klines"
# Échecs RÉSEAU (pas les 404 « crypto non listée ») : (symbole, intervalle, année, mois, erreur).
# download_data.py et run_all.py s'en servent pour s'arrêter avec un code d'erreur au lieu de continuer
# silencieusement avec des données incomplètes.
NETWORK_FAILURES: list[tuple] = []


def strict_mode() -> bool:
    """PUMP_STRICT=1 (posé par run_all.py / make all) : toute donnée requise manquante est une erreur."""
    return os.environ.get("PUMP_STRICT") == "1"


COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def _path(symbol: str, interval: str, year: int, month: int):
    return config.DATA_BINANCE / interval / f"{symbol}-{interval}-{year}-{month:02d}.csv"


def download_month(symbol: str, interval: str, year: int, month: int, timeout: int = 30) -> bool:
    """Télécharge un mois ; renvoie False si le fichier n'existe pas chez Binance."""
    out = _path(symbol, interval, year, month)
    if out.exists():
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{symbol}/{interval}/{symbol}-{interval}-{year}-{month:02d}.zip"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        out.write_bytes(z.read(z.namelist()[0]))
        return True
    except urllib.error.HTTPError:          # 404 : la crypto n'était pas listée ce mois-là
        return False
    except (urllib.error.URLError, TimeoutError, OSError) as e:   # pas d'internet / site bloqué
        print(f"[binance] échec réseau {symbol} {interval} {year}-{month:02d} : {e}")
        NETWORK_FAILURES.append((symbol, interval, year, month, str(e)))
        if strict_mode():
            raise RuntimeError(f"téléchargement Binance impossible ({symbol} {interval} {year}-{month:02d}) : {e}") from e
        return False


def download_many(jobs: list[tuple[str, str, int, int]], workers: int = 8) -> int:
    """jobs = [(symbol, interval, year, month), ...] ; téléchargement en parallèle."""
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(lambda j: download_month(*j), jobs))
    return sum(ok)


def months_between(start: pd.Timestamp, end: pd.Timestamp):
    p = pd.period_range(start.tz_localize(None) if start.tzinfo else start,
                        end.tz_localize(None) if end.tzinfo else end, freq="M")
    return [(x.year, x.month) for x in p]


def _read_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLS)
    if not str(df.iloc[0, 0]).isdigit():   # certains fichiers ont un en-tête
        df = df.iloc[1:].astype(float)
    t = df["open_time"].astype("int64")
    unit = "us" if t.iloc[0] > 1e14 else "ms"
    df.index = pd.to_datetime(t, unit=unit, utc=True)
    df.index.name = "time"
    return df[["open", "high", "low", "close", "volume", "quote_volume", "n_trades", "taker_buy_base"]].astype(float)


def load_klines(symbol: str, interval: str, start, end, download: bool = True) -> pd.DataFrame:
    """Série [start, end] d'un symbole (ex. 'BTCUSDT', 'NASBTC'), en téléchargeant si besoin."""
    start, end = pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start), \
        pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end)
    frames = []
    for y, m in months_between(start, end):
        p = _path(symbol, interval, y, m)
        if not p.exists() and download:
            download_month(symbol, interval, y, m)
        if p.exists():
            frames.append(_read_csv(p))
    if not frames:
        raise FileNotFoundError(f"aucune donnée Binance pour {symbol} {interval} "
                                f"(lancer : python data/download_data.py)")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    return df.loc[start:end]


# ----------------------------------------- variables de prix (famille B, II.B.1)
WINDOWS = [1, 3, 6, 12, 24, 48, 60, 72]


def _features_from_arrays(t_close: np.ndarray, close: np.ndarray, logv: np.ndarray, tau: pd.Timestamp,
                          gap_hours: int = 1) -> dict:
    """Variables sur [tau - (x+1) h, tau - 1 h] à partir de chandeliers HORAIRES (indexés par heure de clôture).

    ret_xh  = log(P_{tau-1h} / P_{tau-1h-x})         rendement sur les x heures avant tau - 1 h
    zvol_xh = (moyenne de log V sur ces x heures - mu) / sigma, mu et sigma sur [tau-30 j, tau-72 h]
    volatility_72h = écart-type des log-rendements horaires sur les 72 h avant tau - 1 h
    """
    cutoff = (tau - pd.Timedelta(hours=gap_hours)).value        # dernière clôture autorisée : <= tau - 1 h
    i = np.searchsorted(t_close, cutoff, side="right")          # nb de bougies connues à tau - 1 h
    if i < 24 * 7:
        return {}
    c, v = close[:i], logv[:i]
    lo = np.searchsorted(t_close, (tau - pd.Timedelta(days=30)).value)
    hi = np.searchsorted(t_close, (tau - pd.Timedelta(hours=72)).value)
    base = v[lo:hi] if hi - lo > 24 * 5 else v[-24 * 30:]
    mu, sd = base.mean(), base.std() + 1e-9
    f = {}
    for x in WINDOWS:
        if i > x:
            f[f"ret_{x}h"] = float(np.log(c[-1] / c[-1 - x]))
            f[f"zvol_{x}h"] = float((v[-x:].mean() - mu) / sd)
    f["volatility_72h"] = float(np.diff(np.log(c[-73:])).std())
    return f


def _close_times_ns(index: pd.DatetimeIndex) -> np.ndarray:
    """Heures de CLÔTURE (ouverture + 1 h) en nanosecondes, quelle que soit l'unité interne de pandas.

    ⚠️ Avec pandas 3, un DatetimeIndex peut être stocké en microsecondes : `.asi8` donnerait alors des µs
    alors que `Timestamp.value` (la coupure tau - 1 h) est en ns -> la coupure serait fausse.
    """
    return ((index + pd.Timedelta(hours=1)).tz_convert("UTC").tz_localize(None)
            .values.astype("datetime64[ns]").astype("int64"))


def price_features_one(k: pd.DataFrame, tau: pd.Timestamp, gap_hours: int = 1) -> dict:
    """Version DataFrame (k indexé par l'heure d'OUVERTURE, comme load_klines)."""
    return _features_from_arrays(_close_times_ns(k.index), k["close"].values, np.log1p(k["volume"].values), tau, gap_hours)


def add_price_features(df: pd.DataFrame, min_coverage: float = 0.8) -> pd.DataFrame:
    """Ajoute la famille B SI les chandeliers de (presque) tous les candidats existent.

    Si seules les cibles avaient des données, la simple présence de la variable révélerait
    la cible : c'est une FUITE. On vérifie donc d'abord la couverture des négatifs.
    """
    hourly_dir = config.DATA_BINANCE / "1h"
    available = {p.stem for p in hourly_dir.glob("*BTC-1h-*.csv")} if hourly_dir.exists() else set()
    if not available:
        raise FileNotFoundError("pas de klines horaires")
    keys = df["coin"] + "BTC-1h-" + df["timestamp"].dt.strftime("%Y-%m")
    cov_neg = keys[df.label == 0].isin(available).mean()
    cov_pos = keys[df.label == 1].isin(available).mean()
    print(f"[famille B] couverture des chandeliers : candidats {cov_neg:.0%}, cibles {cov_pos:.0%}")
    if cov_neg < min_coverage:
        msg = (f"[famille B] couverture < {min_coverage:.0%} : variables de prix NON ajoutées "
               f"(lancer : python data/download_data.py --full)")
        if strict_mode():          # make all / run_all.py : les scores du rapport exigent la famille B
            raise RuntimeError(msg)
        print(msg)
        return df
    rows = {}
    for coin, g in df.groupby("coin"):
        files = sorted(hourly_dir.glob(f"{coin}BTC-1h-*.csv"))
        if not files:
            continue
        k = pd.concat([_read_csv(f) for f in files]).sort_index()
        k = k[~k.index.duplicated()]
        t_close = _close_times_ns(k.index)
        close, logv = k["close"].values, np.log1p(k["volume"].values)
        for idx, tau in g["timestamp"].items():
            rows[idx] = _features_from_arrays(t_close, close, logv, tau)
    pf = pd.DataFrame.from_dict(rows, orient="index")
    print(f"[famille B] {pf.shape[1]} variables ajoutées, {len(pf)}/{len(df)} couples renseignés")
    out = df.join(pf)
    # Valeur manquante = « pas de mouvement anormal connu » (rendement 0, volume habituel).
    # Sinon l'ABSENCE de données (plus fréquente chez les cibles, souvent fraîchement listées) deviendrait
    # elle-même un indice de la cible : une petite fuite.
    cols = list(pf.columns)
    n_missing = int(out[cols].isna().any(axis=1).sum())
    out[cols] = out[cols].fillna(0.0)
    print(f"[famille B] {n_missing} couples sans chandeliers -> valeurs neutres (0)")
    return out
