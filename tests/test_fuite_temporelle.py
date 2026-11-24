"""Règle d'or du sujet : toute variable de l'événement i doit être calculable à tau_i - 1 h.

Méthode : on calcule les variables, puis on MODIFIE violemment tout ce qui se passe après
tau - 1 h. Si une seule variable change, le code regarde le futur -> le test échoue.
"""
import numpy as np
import pandas as pd

from src import binance
from src.features import PROFILE_COLS, _add_history_features

TAU = pd.Timestamp("2021-03-10 18:00", tz="UTC")


def _klines(n_days=40, seed=0):
    """Chandeliers horaires synthétiques indexés par l'heure d'OUVERTURE (comme load_klines)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(TAU - pd.Timedelta(days=n_days), TAU + pd.Timedelta(days=2), freq="h", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    vol = rng.lognormal(10, 0.5, len(idx))
    return pd.DataFrame({"close": close, "volume": vol}, index=idx)


def test_famille_B_ignore_tout_apres_tau_moins_1h():
    k = _klines()
    avant = binance.price_features_one(k, TAU)
    assert avant, "aucune variable calculée"

    k2 = k.copy()
    futur = (k2.index + pd.Timedelta(hours=1)) > TAU - pd.Timedelta(hours=1)   # bougies qui CLÔTURENT après tau - 1 h
    k2.loc[futur, "close"] *= 50          # « pump » énorme dans le futur
    k2.loc[futur, "volume"] *= 1000
    apres = binance.price_features_one(k2, TAU)

    assert avant.keys() == apres.keys()
    for name in avant:
        assert np.isclose(avant[name], apres[name]), f"{name} utilise des données postérieures à tau - 1 h"


def test_famille_B_utilise_bien_la_derniere_bougie_autorisee():
    """Contrôle inverse : la bougie qui clôture exactement à tau - 1 h DOIT être utilisée."""
    k = _klines()
    avant = binance.price_features_one(k, TAU)
    k2 = k.copy()
    derniere = k2.index + pd.Timedelta(hours=1) == TAU - pd.Timedelta(hours=1)
    assert derniere.sum() == 1
    k2.loc[derniere, "close"] *= 2
    apres = binance.price_features_one(k2, TAU)
    assert not np.isclose(avant["ret_1h"], apres["ret_1h"])


def _ranking_df():
    """3 événements du même canal ; candidats A, B, C ; la cible change à chaque fois."""
    rows, eid = [], 0
    for t, cible in [("2021-01-01 12:00", "A"), ("2021-02-01 12:00", "B"), ("2021-03-01 12:00", "C")]:
        for j, coin in enumerate("ABC"):
            r = {"event_id": eid, "channel_id": 7, "timestamp": pd.Timestamp(t, tz="UTC"), "coin": coin,
                 "label": int(coin == cible), "split": "train"}
            r.update({c: float(j + 1 + 0.1 * i) for i, c in enumerate(PROFILE_COLS)})
            rows.append(r)
        eid += 1
    return pd.DataFrame(rows)


def test_historique_du_canal_ignore_les_pumps_futurs():
    df = _ranking_df()
    feats = _add_history_features(df, events=None)
    ev0 = feats[feats.event_id == 0]
    # au premier événement, le canal n'a aucun passé : rien ne doit « savoir » que B et C seront pompées
    assert (ev0.chan_n_past_pumps == 0).all()
    assert (ev0.coin_pumped_by_channel == 0).all()
    assert ev0.dist_bary_channel.isna().all()

    ev2 = feats[feats.event_id == 2].set_index("coin")
    assert (ev2.chan_n_past_pumps == 2).all()                 # seulement les 2 événements passés
    assert ev2.loc["C", "coin_pumped_by_channel"] == 0        # sa propre cible n'est pas comptée
    assert ev2.loc["A", "coin_pumped_by_channel"] == 1


def test_un_pump_a_moins_d_1h_avant_tau_n_est_pas_connu():
    df = _ranking_df()
    # on rapproche l'événement 1 à 30 min avant l'événement 2 : il ne doit PAS entrer dans l'historique
    df.loc[df.event_id == 1, "timestamp"] = pd.Timestamp("2021-03-01 11:30", tz="UTC")
    feats = _add_history_features(df, events=None)
    ev2 = feats[feats.event_id == 2]
    assert (ev2.chan_n_past_pumps == 1).all()


def test_unite_des_dates_ns_meme_si_pandas_stocke_en_microsecondes():
    """Régression : avec pandas 3, `.asi8` peut renvoyer des µs ; la coupure tau - 1 h est en ns."""
    t = pd.Timestamp("2021-03-10 17:00", tz="UTC")
    for unit in ("ns", "us", "ms"):
        idx = pd.DatetimeIndex([t]).as_unit(unit)
        assert binance._close_times_ns(idx)[0] == (t + pd.Timedelta(hours=1)).value
