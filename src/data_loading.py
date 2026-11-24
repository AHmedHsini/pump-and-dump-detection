"""Chargement des données brutes du dépôt de [A1].

Trois sources :
  1. PD_logs_cleaned.txt            -> journal des pumps (1 ligne = 1 canal annonce 1 pump)
  2. coinDate2Statistics_pred3d.json -> stats CoinGecko des CIBLES, 3 jours avant le pump
  3. neg_coin_gecko_statistics.txt   -> stats CoinGecko des AUTRES cryptos (les candidats
                                        non pompés), aussi 3 jours avant
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from . import config

GECKO_COLS = [
    "market_cap_usd", "market_cap_btc", "price_usd", "price_btc",
    "volume_usd", "volume_btc", "twitter", "reddit", "alexa",
]


# --------------------------------------------------------------------- events
def load_events(binance_btc_only: bool = True) -> pd.DataFrame:
    """Journal des événements. Une ligne = un événement e = (h, c*, tau).

    Colonnes ajoutées :
      canal   : identifiant ANONYMISÉ du canal (C001, C002… par ordre de 1re apparition) -> à utiliser
                dans tout ce qui est affiché (règle d'éthique du sujet)
      pump_id : identifiant du pump RÉEL = même crypto + même plateforme + même heure (arrondie à l'heure la plus proche).
                ⚠️ session_id n'est PAS un identifiant partagé : dans le code de [A1]
                (sess_aggregate.py) c'est le numéro de « session de messages » propre à chaque canal.
    """
    df = pd.read_csv(config.DATA_RAW / "PD_logs_cleaned.txt", sep="\t")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["coin"] = df["coin"].astype(str).str.upper()
    df = df.sort_values("timestamp").reset_index(drop=True)
    order = pd.unique(df["channel_id"])
    df["canal"] = df["channel_id"].map({c: f"C{i + 1:03d}" for i, c in enumerate(order)})
    key = df["coin"] + "|" + df["exchange"] + "|" + df["timestamp"].dt.round("h").astype(str)
    df["pump_id"] = pd.factorize(key)[0]
    if binance_btc_only:
        df = df[(df.exchange == "binance") & (df.pair == "BTC")]
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["event_id"] = np.arange(len(df))
    df["split"] = assign_split(df["timestamp"])
    return df


def assign_split(ts: pd.Series) -> pd.Series:
    """Découpage chronologique obligatoire (aucun découpage aléatoire)."""
    t_train = pd.Timestamp(config.TRAIN_END, tz="UTC")
    t_valid = pd.Timestamp(config.VALID_END, tz="UTC")
    return pd.Series(
        np.where(ts < t_train, "train", np.where(ts < t_valid, "valid", "test")),
        index=ts.index,
    )


# ------------------------------------------------------------------ CoinGecko
def _to_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_pos_stats() -> pd.DataFrame:
    """Stats des cibles. Clé = COIN_YYYYMMDD (date du pump), valeurs mesurées à tau - 3 j."""
    with open(config.DATA_RAW / "coinDate2Statistics_pred3d.json") as f:
        raw = json.load(f)
    rows = []
    for key, h in raw.items():
        md = h.get("market_data") or {}
        cd = h.get("community_data") or {}
        ps = h.get("public_interest_stats") or {}
        g = lambda d, k, c: _to_float((d.get(k) or {}).get(c))
        rows.append({
            "key": key,
            "market_cap_usd": g(md, "market_cap", "usd"),
            "market_cap_btc": g(md, "market_cap", "btc"),
            "price_usd": g(md, "current_price", "usd"),
            "price_btc": g(md, "current_price", "btc"),
            "volume_usd": g(md, "total_volume", "usd"),
            "volume_btc": g(md, "total_volume", "btc"),
            "twitter": _to_float(cd.get("twitter_followers")),
            "reddit": _to_float(cd.get("reddit_subscribers")),
            "alexa": _to_float(ps.get("alexa_rank")),
        })
    return pd.DataFrame(rows)


def load_neg_stats() -> pd.DataFrame:
    """Stats des candidats. Clé = COIN_YYYYMMDD où la date est déjà tau - 3 j."""
    df = pd.read_csv(config.DATA_RAW / "neg_coin_gecko_statistics.txt", sep="\t",
                     header=None, names=["key"] + GECKO_COLS, na_values=["None"])
    for c in GECKO_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[["coin", "date"]] = df["key"].str.split("_", n=1, expand=True)
    df["coin"] = df["coin"].str.upper()
    return df.drop_duplicates(["coin", "date"])


# ---------------------------------------------------------- table candidats
def build_candidates(events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Table longue (événement, candidat) avec label = 1 pour la vraie cible.

    Pour un événement à la date D, les candidats sont toutes les cryptos listées
    sur Binance (paire BTC) dont on a les stats CoinGecko à D - 3 jours.
    La vraie cible est ajoutée avec ses propres stats (fichier des positifs).
    """
    if events is None:
        events = load_events()
    pos = load_pos_stats().set_index("key")
    neg = load_neg_stats()
    neg_by_date = {d: g for d, g in neg.groupby("date")}

    parts = []
    for ev in events.itertuples():
        day = ev.timestamp.strftime("%Y%m%d")
        pre3d = (ev.timestamp - pd.Timedelta(days=3)).strftime("%Y%m%d")
        cands = neg_by_date.get(pre3d)
        key = f"{ev.coin}_{day}"
        if cands is None or key not in pos.index:
            continue  # événement sans liste de candidats : ignoré (comme dans [A1])
        cands = cands[cands.coin != ev.coin][["coin"] + GECKO_COLS].copy()
        cands["label"] = 0
        target = pos.loc[[key], GECKO_COLS].copy()
        target.insert(0, "coin", ev.coin)
        target["label"] = 1
        block = pd.concat([target, cands], ignore_index=True)
        block["event_id"] = ev.event_id
        block["channel_id"] = ev.channel_id
        block["session_id"] = ev.session_id
        block["timestamp"] = ev.timestamp
        block["split"] = ev.split
        parts.append(block)
    out = pd.concat(parts, ignore_index=True)
    cols = ["event_id", "channel_id", "session_id", "timestamp", "split", "coin", "label"] + GECKO_COLS
    return out[cols]


# ----------------------------------------------------- embedding de [A1]
def load_wv_embedding() -> np.ndarray:
    """Charge wv_embedding.pkl (tableau numpy 378 x 8) de façon SÉCURISÉE.

    Un fichier pickle peut exécuter du code : on n'autorise que les classes numpy.
    """
    allowed = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"),
               # pickles récents (protocole 5, numpy >= 2) : reconstruction depuis les octets bruts
               ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer")}

    class SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"classe interdite : {module}.{name}")
            module = module.replace("numpy.core", "numpy._core")
            return getattr(__import__(module, fromlist=[name]), name)

    with open(config.DATA_RAW / "wv_embedding.pkl", "rb") as f:
        return SafeUnpickler(f).load()


def load_coin2id_a1() -> dict:
    """Table crypto -> ligne de wv_embedding.pkl utilisée par [A1] (fichier data/raw/coin2id_a1.csv).

    Le dépôt de [A1] ne la fournit pas directement : elle est extraite des fichiers train_sample /
    test_sample (Google Drive de [A1]) qui contiennent les colonnes coin et coin_id.
    """
    p = config.DATA_RAW / "coin2id_a1.csv"
    if not p.exists():
        raise FileNotFoundError("coin2id_a1.csv absent : lancer reproduction_tf1/extract_coin_mapping.py")
    d = pd.read_csv(p)
    return dict(zip(d["coin"].astype(str).str.upper(), d["coin_id"].astype(int)))
