"""Tests unitaires du pipeline de données (E1 : Anas Arifa).

Vérifie la robustesse et la non-régression de :
  1. data/download_data.py (génération des jobs Binance et cohérence des fichiers requis)
  2. src/data_loading.py (découpage temporel chronologique, conformité des schémas)
  3. src/features.py (isolement des colonnes d'apprentissage pour II.B.1)
  4. run_all.py (structure et cohérence des étapes de reproduction)

Tous les tests sont auto-suffisants, sans accès réseau et exécutables en < 2 s.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import json

from src import config, data_loading, features
from data import download_data
import run_all


# ---------------------------------------------------------------------
# 1. Tests download_data.py
# ---------------------------------------------------------------------
def test_download_data_files_presence_spec():
    """Vérifie que la liste des fichiers requis de [A1] est complète et cohérente."""
    expected_files = {
        "PD_logs_cleaned.txt",
        "coinDate2Statistics_pred3d.json",
        "neg_coin_gecko_statistics.txt",
        "neg_binance_required_file_name.txt",
        "binanceSymbol2CoinId.json",
        "wv_embedding.pkl",
        "pred_pump_message.csv",
    }
    assert set(download_data.FILES.values()) == expected_files
    for src_path in download_data.FILES.keys():
        assert src_path.startswith(("Data/", "TargetCoinPrediction/"))


def test_binance_jobs_generation_synthetic(tmp_path, monkeypatch):
    """Vérifie que binance_jobs génère correctement les paires et intervalles sans doublons."""
    # Création d'un mini journal d'événements synthétique
    fake_raw = tmp_path / "raw"
    fake_raw.mkdir(parents=True, exist_ok=True)
    fake_events = pd.DataFrame({
        "channel_id": [1, 2],
        "coin": ["eth", "xrp"],
        "exchange": ["binance", "binance"],
        "pair": ["BTC", "BTC"],
        "timestamp": ["2021-03-15 17:00:00+00:00", "2021-04-10 12:00:00+00:00"],
    })
    fake_events.to_csv(fake_raw / "PD_logs_cleaned.txt", sep="\t", index=False)
    monkeypatch.setattr(download_data.config, "DATA_RAW", fake_raw)

    jobs = download_data.binance_jobs(full=False)
    assert isinstance(jobs, list)
    assert len(jobs) > 0
    # Liste triée et sans doublons
    assert jobs == sorted(jobs)
    assert len(jobs) == len(set(jobs))

    symbols = {j[0] for j in jobs}
    intervals = {j[1] for j in jobs}
    assert "BTCUSDT" in symbols
    assert "ETHBTC" in symbols
    assert "XRPBTC" in symbols
    assert intervals.issubset({"1h", "1m"})


# ---------------------------------------------------------------------
# 2. Tests data_loading.py
# ---------------------------------------------------------------------
def test_assign_split_chronological():
    """Vérifie le respect strict du protocole chronologique (train / valid / test)."""
    dates = pd.to_datetime([
        "2020-12-01 10:00:00+00:00",
        "2021-01-18 23:59:59+00:00",
        "2021-01-19 00:00:00+00:00",
        "2021-05-09 23:59:59+00:00",
        "2021-05-10 00:00:00+00:00",
        "2021-06-01 14:00:00+00:00",
    ])
    splits = data_loading.assign_split(pd.Series(dates))
    assert list(splits) == ["train", "train", "valid", "valid", "test", "test"]


def test_build_candidates_synthetic_pairing(tmp_path, monkeypatch):
    """Vérifie la jointure des candidats et la règle 1 cible positive par événement."""
    fake_raw = tmp_path / "raw"
    fake_raw.mkdir(parents=True, exist_ok=True)

    # 1. Événement synthétique
    ev_df = pd.DataFrame([{
        "channel_id": 10,
        "session_id": 1,
        "coin": "DOGE",
        "exchange": "binance",
        "pair": "BTC",
        "timestamp": pd.Timestamp("2021-02-15 18:00:00", tz="UTC"),
        "canal": "C010",
        "pump_id": 0,
        "event_id": 0,
        "split": "valid",
    }])

    # 2. Cible (tau - 3j = 2021-02-12)
    pos_dict = {
        "DOGE_20210215": {
            "market_data": {"market_cap": {"usd": 5e7, "btc": 1000}, "current_price": {"usd": 0.05, "btc": 1e-6}, "total_volume": {"usd": 1e6, "btc": 20}},
            "community_data": {"twitter_followers": 25000, "reddit_subscribers": 15000},
            "public_interest_stats": {"alexa_rank": 8000},
        }
    }
    (fake_raw / "coinDate2Statistics_pred3d.json").write_text(json.dumps(pos_dict), encoding="utf-8")

    # 3. Candidats négatifs à D - 3j (20210212)
    neg_rows = [
        "LTC_20210212\t1e8\t2000\t150\t0.003\t2e6\t40\t100000\t50000\t1200",
        "XMR_20210212\t8e7\t1600\t200\t0.004\t1.5e6\t30\t80000\t40000\t1500",
    ]
    (fake_raw / "neg_coin_gecko_statistics.txt").write_text("\n".join(neg_rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "DATA_RAW", fake_raw)

    cands = data_loading.build_candidates(ev_df)
    assert len(cands) == 3
    assert (cands["label"] == 1).sum() == 1
    assert cands.loc[cands["label"] == 1, "coin"].iloc[0] == "DOGE"
    assert set(cands.loc[cands["label"] == 0, "coin"]) == {"LTC", "XMR"}


# ---------------------------------------------------------------------
# 3. Tests features.py (jeu de classement II.B.1)
# ---------------------------------------------------------------------
def test_feature_columns_clean_separation():
    """Vérifie que les métadonnées et colonnes brutes sont strictement isolées des features."""
    sample_df = pd.DataFrame({
        "event_id": [0], "channel_id": [1], "session_id": [1], "timestamp": [pd.Timestamp.now()],
        "split": ["train"], "coin": ["ETH"], "label": [1],
        "market_cap_usd": [1e6], "twitter": [500],
        "log_market_cap_usd": [13.8], "rank_log_market_cap_usd": [0.5], "turnover": [-2.1]
    })
    cols = features.feature_columns(sample_df)
    for forbidden in ["event_id", "channel_id", "session_id", "timestamp", "split", "coin", "label", "market_cap_usd", "twitter"]:
        assert forbidden not in cols, f"{forbidden} ne doit pas être inclus dans les variables d'entrée"
    assert "log_market_cap_usd" in cols
    assert "rank_log_market_cap_usd" in cols
    assert "turnover" in cols


# ---------------------------------------------------------------------
# 4. Tests run_all.py (orchestration de la chaîne)
# ---------------------------------------------------------------------
def test_run_all_structure_and_steps():
    """Vérifie la conformité des étapes d'orchestration dans run_all.py."""
    expected_steps = ["data", "tf1", "mapping", "notebooks", "figures"]
    assert run_all.STEPS == expected_steps
    for step in expected_steps:
        func = getattr(run_all, f"step_{step}", None)
        assert callable(func), f"Étape '{step}' non implémentée sous forme de fonction callable"


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        class MonkeyPatchMock:
            def __init__(self):
                self._undo = []
            def setattr(self, obj, attr, val):
                old = getattr(obj, attr)
                self._undo.append((obj, attr, old))
                setattr(obj, attr, val)
            def finish(self):
                for obj, attr, old in reversed(self._undo):
                    setattr(obj, attr, old)

        # Run with mock tmp_path & monkeypatch
        mp = MonkeyPatchMock()
        try:
            test_download_data_files_presence_spec()
            test_binance_jobs_generation_synthetic(Path(tmp_dir), mp)
            test_assign_split_chronological()
            test_build_candidates_synthetic_pairing(Path(tmp_dir), mp)
            test_feature_columns_clean_separation()
            test_run_all_structure_and_steps()
            print("TOUS LES TESTS DU PIPELINE (E1 : Anas Arifa) SONT VALIDES ET PASSENT EN SUCCES !")
        finally:
            mp.finish()
