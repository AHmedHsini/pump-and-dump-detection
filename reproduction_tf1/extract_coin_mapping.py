"""Extrait la table crypto -> ligne de wv_embedding.pkl utilisée par [A1] (pour SNN_S en PyTorch, notebook 08).

    python reproduction_tf1/extract_coin_mapping.py

Lit train_sample.csv et test_sample.csv (colonnes 4 = coin, 5 = coin_id, cf. data_loader.py de [A1])
et écrit data/raw/coin2id_a1.csv. Fonctionne avec le Python du projet (pas besoin de TensorFlow).
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FEAT = HERE / "A1_repo" / "TargetCoinPrediction" / "FeatGeneration" / "feature"
OUT = HERE.parent / "data" / "raw" / "coin2id_a1.csv"

parts = []
for name in ("train_sample.csv", "test_sample.csv"):
    p = FEAT / name
    if not p.exists():
        raise SystemExit(f"{p} absent : lancer d'abord reproduction_tf1/run_tf1.py (étape de téléchargement)")
    d = pd.read_csv(p, header=None, usecols=[3, 4], names=["coin", "coin_id"], dtype=str)
    d = d[d["coin"] != "coin"]                       # au cas où il y aurait une ligne d'en-tête
    parts.append(d)
m = pd.concat(parts).drop_duplicates()
m["coin_id"] = pd.to_numeric(m["coin_id"], errors="coerce")
m = m.dropna().astype({"coin_id": int}).drop_duplicates("coin").sort_values("coin_id")
dups = m["coin_id"].duplicated().sum()
m.to_csv(OUT, index=False)
print(f"{len(m)} cryptos -> {OUT} (identifiants de {m.coin_id.min()} à {m.coin_id.max()} ; doublons d'identifiant : {dups})")
