"""Tests de la chaîne reproductible (make all) et de l'horodatage des alarmes. Sans internet, < 5 s."""
import subprocess
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import binance, ts_models

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------- horodatage des alarmes (notebooks 06 et 10)
def _klines_ouverture(debut, n):
    idx = pd.date_range(debut, periods=n, freq="h", tz="UTC")          # index Binance = heure d'OUVERTURE
    return pd.DataFrame({"close": np.linspace(1, 2, n), "volume": np.ones(n)}, index=idx)


def test_bougie_datee_a_sa_cloture():
    k = _klines_ouverture("2021-06-01 00:00", 5)
    kc = ts_models.index_at_close(k)
    assert kc.index[0] == pd.Timestamp("2021-06-01 01:00", tz="UTC")
    assert (kc.values == k.values).all()                               # mêmes valeurs, seule la date change
    assert k.index[0] == pd.Timestamp("2021-06-01 00:00", tz="UTC")    # l'original n'est pas modifié


def test_bougie_ouverte_a_tau_moins_1h_arrive_trop_tard():
    """La bougie ouverte à tau - 1 h n'est connue qu'à tau : une alarme sur elle ne compte pas comme détection."""
    tau = pd.Timestamp("2021-06-03 16:00", tz="UTC")
    k = ts_models.index_at_close(_klines_ouverture("2021-06-01 00:00", 80))
    ouverte_a_tau_moins_1h = k.index[k.index == tau]                     # datée tau après re-datation
    assert len(ouverte_a_tau_moins_1h) == 1
    assert not ts_models.detection_metrics(ouverte_a_tau_moins_1h, tau)["detected"]
    derniere_autorisee = k.index[k.index == tau - pd.Timedelta(hours=1)]  # ouverte à tau - 2 h, close à tau - 1 h
    m = ts_models.detection_metrics(derniere_autorisee, tau)
    assert m["detected"] and m["lead_hours"] == 1


# ------------------------------------------------- échecs bloquants de make all
def test_echec_reseau_binance_signale_et_bloquant_en_mode_strict(tmp_path, monkeypatch):
    monkeypatch.setattr(binance.config, "DATA_BINANCE", tmp_path)
    monkeypatch.setattr(binance, "NETWORK_FAILURES", [])

    def pas_de_reseau(*a, **k):
        raise urllib.error.URLError("hors ligne")
    monkeypatch.setattr(binance.urllib.request, "urlopen", pas_de_reseau)

    monkeypatch.delenv("PUMP_STRICT", raising=False)
    assert binance.download_month("XYZBTC", "1h", 2021, 1) is False
    assert len(binance.NETWORK_FAILURES) == 1                            # compté -> download_data.py sort avec le code 1
    monkeypatch.setenv("PUMP_STRICT", "1")
    with pytest.raises(RuntimeError):
        binance.download_month("XYZBTC", "1h", 2021, 2)


def test_famille_B_incomplete_est_une_erreur_en_mode_strict(tmp_path, monkeypatch):
    d = tmp_path / "1h"
    d.mkdir()
    (d / "AAABTC-1h-2021-06.csv").write_text("")                         # un seul candidat sur 10 a ses chandeliers
    monkeypatch.setattr(binance.config, "DATA_BINANCE", tmp_path)
    df = pd.DataFrame({"coin": [c * 3 for c in "ABCDEFGHIJ"], "label": [1] + [0] * 9,
                       "timestamp": pd.Timestamp("2021-06-15", tz="UTC")})
    monkeypatch.delenv("PUMP_STRICT", raising=False)
    assert binance.add_price_features(df) is df                          # hors make all : avertissement seulement
    monkeypatch.setenv("PUMP_STRICT", "1")
    with pytest.raises(RuntimeError):
        binance.add_price_features(df)


def test_run_all_sort_avec_un_code_non_nul_en_cas_d_echec():
    r = subprocess.run([sys.executable, str(ROOT / "run_all.py"), "--only", "99"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=ROOT)
    assert r.returncode == 1
    assert "ÉCHEC" in r.stderr


def test_make_all_et_run_all_sont_la_meme_commande():
    mk = (ROOT / "Makefile").read_text(encoding="utf-8")
    bloc = mk.split("\nall:", 1)[1].split("\n\n", 1)[0]
    assert bloc.strip() == "$(PY) run_all.py"


def test_tf1_resume_sur_graines_epoque_30_et_ecart_type_echantillon():
    """08b_snn_tf1.csv : moyenne ± écart-type d'échantillon (ddof = 1) à l'époque 30 fixée, et meilleure
    époque choisie graine par graine (comparaison « comme [A1] » seulement)."""
    import importlib.util
    import pandas as pd
    spec = importlib.util.spec_from_file_location("run_tf1", ROOT / "reproduction_tf1" / "run_tf1.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    rows = []
    for g, (h30, h20) in enumerate([(0.50, 0.60), (0.60, 0.40), (0.70, 0.50)]):
        for ep, h in ((20, h20), (30, h30)):
            rows.append({"modèle": "snn", "graine": g, "epoch": ep, **{k: h for k in r.METRICS}})
    t = r.summarize(pd.DataFrame(rows)).set_index("modèle")
    prot = t.loc["SNN TF1 (époque 30, protocole)"]
    assert prot["HR@10"] == "0.600 ± 0.100" and prot["graines"] == 3       # std([.5,.6,.7], ddof=1) = 0.1
    best = t.loc["SNN TF1 (meilleure époque sur le test par graine, comme [A1])"]
    assert best["époques"] == "20 30 30" and best["HR@10"] == "0.633 ± 0.058"
