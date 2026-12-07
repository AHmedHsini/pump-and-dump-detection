"""Tests unitaires de la partie E3 : étude d'événement (I.3) et ARMA–GARCH (II.A.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import event_study as es
from src import ts_models as ts


def _synthetic_klines(tau: pd.Timestamp, n_days: int = 35, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(tau - pd.Timedelta(days=n_days), tau + pd.Timedelta(hours=4), freq="h", tz="UTC")
    r_m = rng.normal(0.0, 0.005, len(idx))
    r_pair = 0.001 + 0.5 * r_m + rng.normal(0.0, 1e-4, len(idx))
    p_m = 10_000.0 * np.exp(np.cumsum(r_m))
    p_pair = 0.01 * np.exp(np.cumsum(r_pair))
    vol = rng.lognormal(8.0, 0.2, len(idx))
    return (
        pd.DataFrame({"close": p_pair, "volume": vol}, index=idx),
        pd.DataFrame({"close": p_m, "volume": vol}, index=idx),
    )


def test_coin_usd_returns_addition_et_decalage_cloture():
    tau = pd.Timestamp("2021-05-01 17:00", tz="UTC")
    kc, km = _synthetic_klines(tau, n_days=5)
    df = es.coin_usd_returns(kc, km)
    assert df.index[0] == kc.index[1] + pd.Timedelta(hours=1)
    assert np.allclose(df["r_c"], df["r_btc_pair"] + df["r_m"])


def test_market_model_estime_alpha_beta_et_refuse_fenetre_courte():
    tau = pd.Timestamp("2021-05-01 17:00", tz="UTC")
    kc, km = _synthetic_klines(tau, n_days=35, seed=1)
    df = es.coin_usd_returns(kc, km)
    mm = es.market_model(df, tau)
    # r_c = r_btc_pair + r_m = 0.001 + 1.5 * r_m + bruit
    assert mm["alpha"] == pytest.approx(0.001, abs=1e-4)
    assert mm["beta"] == pytest.approx(1.5, abs=1e-2)
    assert mm["R2"] > 0.99

    df_short = df.loc[tau - pd.Timedelta(days=5):]
    with pytest.raises(ValueError, match="fenêtre d'estimation trop courte"):
        es.market_model(df_short, tau)


def test_abnormal_et_car_sans_fuite_apres_tau_moins_1h():
    tau = pd.Timestamp("2021-05-01 17:00", tz="UTC")
    kc, km = _synthetic_klines(tau, n_days=35, seed=2)
    df = es.coin_usd_returns(kc, km)
    # Injecte un pré-pump connu à k = -3, -2, -1 et un saut massif à k = 0 (connu seulement à tau)
    df.loc[tau - pd.Timedelta(hours=2), "r_c"] += 0.02
    df.loc[tau - pd.Timedelta(hours=1), "r_c"] += 0.03
    mm = es.market_model(df, tau)

    w_before = es.abnormal(df, mm, tau)
    car_6_before = es.car(w_before["AR"], 6)
    assert car_6_before == pytest.approx(0.05, abs=2e-3)

    df_shock = df.copy()
    df_shock.loc[tau, "r_c"] += 0.80
    w_after = es.abnormal(df_shock, mm, tau)
    assert es.car(w_after["AR"], 6) == pytest.approx(car_6_before, abs=1e-12)


def test_car_tests_student_et_wilcoxon():
    cars = pd.Series([0.02, 0.04, 0.03, 0.05, 0.01, 0.06, 0.025, 0.035])
    res = es.test_car(cars)
    assert res["N"] == len(cars)
    assert res["CAR moyen"] == pytest.approx(cars.mean())
    assert res["CAR médian"] == pytest.approx(cars.median())
    assert res["p Student"] < 0.01
    assert res["p Wilcoxon"] < 0.01
    assert res["part > 0"] == pytest.approx(1.0)


def test_anatomy_1m_mesure_pic_demi_vie_et_rendement_60min():
    tau = pd.Timestamp("2021-05-01 17:00:15", tz="UTC")
    t0 = tau.floor("min")
    idx = pd.date_range(t0 - pd.Timedelta(minutes=5), t0 + pd.Timedelta(minutes=60), freq="min", tz="UTC")
    close = np.full(len(idx), 100.0)
    high = np.full(len(idx), 100.0)
    i0 = idx.get_loc(t0)
    high[i0 + 2] = 120.0                 # pic +20 % à +2 min ; demi-hauteur = 110
    close[i0 + 2] = 118.0
    close[i0 + 3] = 114.0
    close[i0 + 4] = 112.0
    close[i0 + 5] = 109.0                # repasse sous 110 à +5 min -> demi-vie = 3 min
    close[i0 + 60] = 95.0                # -5 % à +60 min
    k1m = pd.DataFrame({"high": high, "close": close}, index=idx)

    anat = es.anatomy(k1m, tau, horizon_min=60)
    assert anat["P0"] == pytest.approx(100.0)
    assert anat["gain_max_%"] == pytest.approx(20.0)
    assert anat["minutes_jusqu_au_pic"] == pytest.approx(2.0)
    assert anat["demi_vie_dump_min"] == pytest.approx(3.0)
    assert anat["rendement_60min_%"] == pytest.approx(-5.0)


def test_stationarity_tests_distingue_bruit_blanc_et_marche_aleatoire():
    rng = np.random.default_rng(7)
    white_noise = pd.Series(rng.normal(0.0, 0.01, 600))
    res_stat = ts.stationarity_tests(white_noise)
    assert res_stat["ADF_p"] < 0.05
    assert res_stat["KPSS_p"] > 0.05

    random_walk = pd.Series(np.cumsum(np.random.default_rng(0).normal(0.0, 1.0, 600)))
    res_rw = ts.stationarity_tests(random_walk)
    assert res_rw["ADF_p"] > 0.05
    assert res_rw["KPSS_p"] < 0.05


def test_fit_arma_garch_student_et_filtre_hors_echantillon():
    pytest.importorskip("arch")
    rng = np.random.default_rng(12)
    n = 550
    r = np.zeros(n)
    sig2 = np.full(n, 1e-4)
    innov = rng.standard_t(df=4.0, size=n) / np.sqrt(4.0 / 2.0)
    for t in range(1, n):
        sig2[t] = 2e-5 + 0.12 * (r[t - 1] ** 2) + 0.75 * sig2[t - 1]
        r[t] = 0.1 * r[t - 1] + np.sqrt(sig2[t]) * innov[t]

    idx = pd.date_range("2021-03-01", periods=n, freq="h", tz="UTC")
    s_train = pd.Series(r[:450], index=idx[:450])
    s_test = pd.Series(r[450:], index=idx[450:])

    fit = ts.fit_arma_garch(s_train, p=1, q=0)
    assert fit["nu"] > 2.0
    assert 0.0 <= fit["persistence"] <= 1.0 + 1e-6
    assert np.isfinite(fit["eta"]).all()
    assert np.isfinite(fit["sigma"]).all()

    eta_oos = fit["resid_fn"](s_test)
    assert len(eta_oos) == len(s_test)
    assert np.isfinite(eta_oos).all()
