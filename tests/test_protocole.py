"""Découpage chronologique, métriques HR@k, CUSUM et chargement sécurisé (sujet : protocole obligatoire)."""
import pickle
from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from src import config, data_loading, metrics, ts_models


# ---------------------------------------------------------------- découpage
def test_decoupage_chronologique_aux_bonnes_dates():
    ts = pd.Series(pd.to_datetime(["2021-01-18 23:59", "2021-01-19 00:00", "2021-05-09 23:59",
                                   "2021-05-10 00:00"], utc=True))
    assert list(data_loading.assign_split(ts)) == ["train", "valid", "valid", "test"]


def test_decoupage_jamais_aleatoire():
    ts = pd.Series(pd.date_range("2020-06-01", "2021-09-01", freq="7h", tz="UTC"))
    s = data_loading.assign_split(ts)
    ordre = s.map({"train": 0, "valid": 1, "test": 2}).values
    assert (np.diff(ordre) >= 0).all(), "un événement plus ancien se retrouve après un plus récent"


# ---------------------------------------------------------------- métriques
def test_rang_et_hit_ratio_sur_un_exemple_a_la_main():
    e = np.array([0, 0, 0, 1, 1, 1])
    y = np.array([0, 1, 0, 0, 0, 1])
    s = np.array([0.9, 0.5, 0.1, 0.8, 0.7, 0.6])     # cible 2e dans l'événement 0, 3e dans le 1
    r = metrics.target_ranks(e, y, s)
    assert r.to_dict() == {0: 2, 1: 3}
    hr = metrics.hit_ratio(r, ks=[1, 2, 3])
    assert hr == {"HR@1": 0.0, "HR@2": 0.5, "HR@3": 1.0}


def test_ex_aequo_departages_au_hasard():
    """Un modèle qui donne le même score à tout le monde ne doit pas obtenir HR@1 = 1."""
    n_ev, n_cand = 2000, 10
    e = np.repeat(np.arange(n_ev), n_cand)
    y = np.tile(np.eye(n_cand)[0], n_ev)
    hr1 = metrics.hit_ratio(metrics.target_ranks(e, y, np.zeros(len(e))), ks=[1])["HR@1"]
    assert abs(hr1 - 1 / n_cand) < 0.03


def test_baseline_hasard_formule():
    df = pd.DataFrame({"event_id": [0] * 4 + [1] * 20})
    base = metrics.random_baseline(df, ks=[1, 10])
    assert base["HR@1"] == pytest.approx((1 / 4 + 1 / 20) / 2)
    assert base["HR@10"] == pytest.approx((1 + 10 / 20) / 2)


def test_diebold_mariano_detecte_un_modele_vraiment_meilleur():
    rng = np.random.default_rng(0)
    e_bon, e_mauvais = rng.normal(0, 1, 500), rng.normal(0, 3, 500)
    assert metrics.diebold_mariano(e_mauvais, e_bon)["p_value"] < 0.01
    assert metrics.diebold_mariano(e_bon, e_bon + 1e-12 * rng.normal(size=500))["p_value"] > 0.05


# ---------------------------------------------------------------- CUSUM
def test_cusum_silencieux_sans_derive_et_alarme_apres_une_derive():
    S, a = ts_models.cusum(np.zeros(200), k=0.5, h=5)
    assert not a.any() and (S == 0).all()
    u = np.r_[np.zeros(50), np.full(20, 2.0)]          # dérive de +2 à partir de t = 50
    S, a = ts_models.cusum(u, k=0.5, h=5)
    first = int(np.argmax(a))
    assert first == 50 + 3                               # 4 pas de +1,5 > 5
    assert S[first] == 0                                 # remise à zéro après l'alarme


def test_detection_alarme_a_tau_est_trop_tard():
    tau = pd.Timestamp("2021-03-01 12:00", tz="UTC")
    trop_tard = ts_models.detection_metrics(pd.DatetimeIndex([tau]), tau)
    assert not trop_tard["detected"]
    a_temps = ts_models.detection_metrics(pd.DatetimeIndex([tau - pd.Timedelta(hours=2)]), tau)
    assert a_temps["detected"] and a_temps["lead_hours"] == 2


# ---------------------------------------------------------------- sécurité
def test_pickle_non_numpy_refuse(tmp_path, monkeypatch):
    """wv_embedding.pkl vient d'un dépôt externe : on refuse tout objet qui n'est pas un tableau numpy."""
    monkeypatch.setattr(config, "DATA_RAW", tmp_path)
    (tmp_path / "wv_embedding.pkl").write_bytes(pickle.dumps(OrderedDict(a=1)))
    with pytest.raises(pickle.UnpicklingError):
        data_loading.load_wv_embedding()


@pytest.mark.parametrize("protocole", [3, 4, pickle.HIGHEST_PROTOCOL])
def test_pickle_numpy_accepte(tmp_path, monkeypatch, protocole):
    """Ancien format (celui de [A1]) et format récent (numpy 2 / Python 3.14) doivent tous deux passer."""
    monkeypatch.setattr(config, "DATA_RAW", tmp_path)
    arr = np.arange(24, dtype=np.float32).reshape(3, 8)
    (tmp_path / "wv_embedding.pkl").write_bytes(pickle.dumps(arr, protocol=protocole))
    assert np.array_equal(data_loading.load_wv_embedding(), arr)
