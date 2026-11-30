"""Construction du jeu de données de classement (sujet II.B.1).

Chaque ligne = un couple (événement, candidat). Règle d'or : toute variable de
l'événement i doit être calculable à tau_i - 1 h (aucune fuite temporelle).

Familles de variables :
  A. Cryptomonnaie (CoinGecko à tau - 3 j)              -> log_mcap, log_volume, ...
  B. Rendements / volumes Binance avant le pump          -> optionnel (si klines téléchargés)
  C. Historique du canal (événements passés uniquement)  -> n_past_pumps, coin_pumped_by_channel, ...
  D. Interactions                                        -> distance au barycentre des cibles passées
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data_loading import GECKO_COLS, build_candidates, load_events

LOG_COLS = ["log_" + c for c in GECKO_COLS]
# variables utilisées pour décrire une crypto (vecteur x_c du sujet I.4)
PROFILE_COLS = ["log_market_cap_usd", "log_price_usd", "log_volume_usd", "log_twitter", "log_reddit"]


def _add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    for c in GECKO_COLS:
        x = df[c].clip(lower=0)
        if c not in ("twitter", "reddit"):
            x = x.replace(0, np.nan)   # chez CoinGecko, 0 = « inconnu » (pas une vraie capitalisation nulle)
        df["log_" + c] = np.log1p(x)
        if c in ("twitter", "reddit", "alexa"):
            df["missing_" + c] = df[c].isna().astype(int)
    # ratio volume / capitalisation : liquidité relative
    df["turnover"] = df["log_volume_usd"] - df["log_market_cap_usd"]
    return df


def _add_within_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Position du candidat PARMI les autres candidats du même événement."""
    g = df.groupby("event_id")
    for c in ["log_market_cap_usd", "log_volume_usd", "log_twitter", "turnover"]:
        df["rank_" + c] = g[c].rank(pct=True)
        mu, sd = g[c].transform("mean"), g[c].transform("std")
        df["z_" + c] = (df[c] - mu) / sd.replace(0, np.nan)
    return df


def _add_history_features(df: pd.DataFrame, events: pd.DataFrame, gap_hours: float = 1.0) -> pd.DataFrame:
    """Historique du canal et de la crypto, calculé STRICTEMENT avant tau - 1 h."""
    targets = df[df.label == 1][["event_id", "channel_id", "timestamp", "coin"] + PROFILE_COLS]
    targets = targets.sort_values("timestamp").reset_index(drop=True)

    # standardisation estimée sur l'entraînement seulement (pas de fuite)
    train_mask = df.split == "train"
    mu = df.loc[train_mask, PROFILE_COLS].mean()
    sd = df.loc[train_mask, PROFILE_COLS].std().replace(0, 1)

    feats = []
    for eid, block in df.groupby("event_id", sort=False):
        tau = block["timestamp"].iloc[0]
        h = block["channel_id"].iloc[0]
        cutoff = tau - pd.Timedelta(hours=gap_hours)
        past = targets[targets.timestamp < cutoff]
        past_h = past[past.channel_id == h]

        n_past = len(past_h)
        counts_h = past_h.coin.value_counts()
        counts_all = past.coin.value_counts()
        last_all = (tau - past.groupby("coin").timestamp.max()).dt.total_seconds() / 3600

        f = pd.DataFrame(index=block.index)
        f["chan_n_past_pumps"] = n_past
        f["coin_pumped_by_channel"] = block.coin.map(counts_h).fillna(0).values
        f["coin_pumped_by_any"] = block.coin.map(counts_all).fillna(0).values
        hours_since = block.coin.map(last_all.astype(float)) if len(last_all) else pd.Series(np.nan, index=block.index)
        f["log_hours_since_last_pump"] = np.log1p(hours_since.fillna(1e5)).values

        # distance / cosinus au barycentre des cibles passées du canal (famille D)
        X = ((block[PROFILE_COLS].fillna(mu) - mu) / sd).values
        if n_past > 0:
            P = ((past_h[PROFILE_COLS].fillna(mu) - mu) / sd).values
            bary = P.mean(axis=0)
            f["dist_bary_channel"] = np.linalg.norm(X - bary, axis=1)
            nb = np.linalg.norm(bary) + 1e-9
            f["cos_bary_channel"] = (X @ bary) / (np.linalg.norm(X, axis=1) + 1e-9) / nb
        else:
            f["dist_bary_channel"] = np.nan   # démarrage à froid côté canal
            f["cos_bary_channel"] = np.nan
        # barycentre global des cibles passées (tous canaux)
        if len(past) > 0:
            G = ((past[PROFILE_COLS].fillna(mu) - mu) / sd).values.mean(axis=0)
            f["dist_bary_global"] = np.linalg.norm(X - G, axis=1)
        else:
            f["dist_bary_global"] = np.nan
        feats.append(f)
    return df.join(pd.concat(feats))


def build_ranking_dataset(save: bool = True) -> pd.DataFrame:
    events = load_events()
    df = build_candidates(events)
    df = _add_log_features(df)
    df = _add_within_event_features(df)
    df = _add_history_features(df, events)
    # variables Binance (famille B) si les chandeliers ont été téléchargés
    from .binance import add_price_features, strict_mode
    try:
        df = add_price_features(df)
    except FileNotFoundError:
        if strict_mode():          # make all : pas de classement « au rabais » sans la famille B
            raise
        print("[famille B] chandeliers horaires absents : variables de prix NON ajoutées")
    df = df.sort_values(["event_id", "label"], ascending=[True, False]).reset_index(drop=True)
    if save:
        df.to_parquet(config.DATA_PROCESSED / "ranking_dataset.parquet", index=False)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"event_id", "channel_id", "session_id", "timestamp", "split", "coin", "label"} | set(GECKO_COLS)
    return [c for c in df.columns if c not in excluded]


def load_ranking_dataset() -> pd.DataFrame:
    p = config.DATA_PROCESSED / "ranking_dataset.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return build_ranking_dataset()


# ------------------------------------------------- séquences pour le DL
def build_sequences(df: pd.DataFrame, max_len: int = config.MAX_SEQ_LEN, gap_hours: float = 1.0):
    """Pour chaque événement : les L dernières cibles du canal AVANT tau - 1 h.

    Retourne un dict event_id -> (coin_ids[L], feats[L, d], mask[L]) avec
    remplissage à gauche (les plus récents à droite, position L-1).
    """
    coins = sorted(df.coin.unique())
    coin2id = {c: i + 1 for i, c in enumerate(coins)}  # 0 = remplissage
    seq_cols = PROFILE_COLS
    mu = df.loc[df.split == "train", seq_cols].mean()
    sd = df.loc[df.split == "train", seq_cols].std().replace(0, 1)

    targets = df[df.label == 1].sort_values("timestamp")
    targets = targets.assign(cid=targets.coin.map(coin2id))
    tz = ((targets[seq_cols].fillna(mu) - mu) / sd).values
    seqs = {}
    for ev in targets.itertuples():
        cutoff = ev.timestamp - pd.Timedelta(hours=gap_hours)
        m = ((targets.channel_id == ev.channel_id) & (targets.timestamp < cutoff)).values
        idx = np.where(m)[0][-max_len:]
        ids = np.zeros(max_len, dtype=np.int64)
        fe = np.zeros((max_len, len(seq_cols)), dtype=np.float32)
        mask = np.zeros(max_len, dtype=np.float32)
        n = len(idx)
        if n:
            ids[-n:] = targets.cid.values[idx]
            fe[-n:] = tz[idx]
            mask[-n:] = 1
        seqs[ev.event_id] = (ids, fe, mask)
    return seqs, coin2id
