"""Vérifications complémentaires du classement (II.B), sans réentraîner de modèle.

1. Référence naïve « plus petite capitalisation d'abord » sur les mêmes candidats de test.
2. Bootstrap apparié groupé par pump réel (pump_id) : les relais d'un même pump ne sont pas indépendants.
3. Aucun pump réel (pump_id) ne doit apparaître dans deux découpages (train / valid / test).

Entrées : data/processed/ranking_dataset.parquet, results/ml_test_scores.parquet (scores de test
moyennés sur 5 graines, écrits par 07_machine_learning_xai). Sortie :
results/partie2_modelisation/tables/07_verifications_complementaires.csv
Usage (racine du projet) : python notebooks/partie2_modelisation/verif_complementaires.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data_loading import load_events  # noqa: E402
from src.metrics import hit_ratio, random_baseline, target_ranks  # noqa: E402

KS = config.HR_KS
N_BOOT = 10_000

rk = pd.read_parquet(config.DATA_PROCESSED / "ranking_dataset.parquet")
sc = pd.read_parquet(config.RESULTS / "ml_test_scores.parquet")
ev = load_events()
pump_of = ev.set_index("event_id")["pump_id"]
rows = []

# --------------------------------------------------------------- 3. pumps et découpages
ev_rk = ev[ev.event_id.isin(rk.event_id.unique())]
for name, d in [("journal Binance/BTC", ev), ("jeu de classement", ev_rk)]:
    n_split = d.groupby("pump_id")["split"].nunique()
    rows.append({"verification": f"pumps a cheval sur 2 decoupages ({name})", "valeur": int((n_split > 1).sum())})
    for s in ["train", "valid", "test"]:
        ds = d[d.split == s]
        rows.append({"verification": f"{name} - {s} : evenements / pumps distincts",
                     "valeur": f"{len(ds)} / {ds.pump_id.nunique()}"})

# --------------------------------------------------------------- 1. référence capitalisation
te = rk[rk.split == "test"].copy()
assert len(te) == len(sc) and te.event_id.nunique() == sc.event_id.nunique()
# plus petite capitalisation en tête ; capitalisation inconnue -> en queue (ex aequo tirés au hasard)
te["s_cap"] = (-te["log_market_cap_usd"]).fillna(-np.inf)
ranks_cap = target_ranks(te.event_id.values, te.label.values, te.s_cap.values)
hr_cap = hit_ratio(ranks_cap, KS)
hr_rand = random_baseline(te, KS)
for k in KS:
    rows.append({"verification": f"HR@{k} plus petite capitalisation d'abord", "valeur": round(hr_cap[f"HR@{k}"], 3)})
    rows.append({"verification": f"HR@{k} hasard", "valeur": round(hr_rand[f"HR@{k}"], 3)})
rows.append({"verification": "part des cibles de test sans capitalisation connue",
             "valeur": round(float(te[te.label == 1].log_market_cap_usd.isna().mean()), 3)})

hits = {m: (target_ranks(sc.event_id.values, sc.label.values, sc[m].values) <= 10).sort_index()
        for m in ["RF", "XGB", "LGBM"]}
hits["cap"] = (ranks_cap <= 10).sort_index()
for m in ["RF", "XGB", "LGBM"]:
    rows.append({"verification": f"HR@10 {m} (scores moyennes sur 5 graines)", "valeur": round(float(hits[m].mean()), 3)})


# --------------------------------------------------------------- 2. bootstrap groupé
def bootstrap(a: pd.Series, b: pd.Series, grouped: bool, seed: int = 0) -> tuple[float, float, float, float]:
    d = (a.astype(float) - b.astype(float))
    rng = np.random.default_rng(seed)
    if grouped:
        g = d.groupby(pump_of.reindex(d.index).values).agg(["sum", "count"])
        idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
        boots = g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1)
    else:
        idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        boots = d.values[idx].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return float(d.mean()), float(lo), float(hi), float(p)


n_pumps_test = pump_of.reindex(hits["RF"].index).nunique()
rows.append({"verification": "evenements de test / pumps distincts", "valeur": f"{len(hits['RF'])} / {n_pumps_test}"})
for a, b in [("LGBM", "XGB"), ("RF", "cap"), ("LGBM", "cap")]:
    for grouped in (False, True):
        diff, lo, hi, p = bootstrap(hits[a], hits[b], grouped)
        lab = "groupe par pump" if grouped else "par evenement"
        rows.append({"verification": f"bootstrap {a} - {b} ({lab})",
                     "valeur": f"diff {diff:+.3f}, IC95 [{lo:+.3f} ; {hi:+.3f}], p = {p:.3f}"})

out = pd.DataFrame(rows)
dest = config.RESULTS / "partie2_modelisation" / "tables" / "07_verifications_complementaires.csv"
out.to_csv(dest, index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 120)
print(out.to_string(index=False))
print(f"\n-> {dest.relative_to(ROOT)}")
