"""Métriques et tests statistiques pour le classement (sujet II.B.3 et II.C)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

from . import config


def target_ranks(event_ids: np.ndarray, labels: np.ndarray, scores: np.ndarray, seed: int = 0) -> pd.Series:
    """Rang rho_i de la vraie cible dans chaque événement (1 = première place).

    Les ex-aequo sont départagés au hasard (sinon un modèle qui donne le même score
    à tout le monde aurait HR@1 = 1, ce qui serait absurde).
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"e": event_ids, "y": labels, "s": scores, "u": rng.random(len(scores))})
    df = df.sort_values(["e", "s", "u"], ascending=[True, False, False])
    df["rank"] = df.groupby("e").cumcount() + 1
    return df[df.y == 1].set_index("e")["rank"]


def hit_ratio(ranks: pd.Series, ks=config.HR_KS) -> dict:
    """HR@k = (1/N) * somme 1{rho_i <= k}."""
    return {f"HR@{k}": float((ranks <= k).mean()) for k in ks}


def evaluate(event_ids, labels, scores, ks=config.HR_KS) -> dict:
    r = target_ranks(np.asarray(event_ids), np.asarray(labels), np.asarray(scores))
    out = hit_ratio(r, ks)
    out["AUC-PR"] = float(average_precision_score(labels, scores))
    out["MRR"] = float((1.0 / r).mean())
    return out


def random_baseline(df: pd.DataFrame, ks=config.HR_KS) -> dict:
    """Ce que donnerait un classement au hasard : E[HR@k] = moyenne de min(k, n_i)/n_i."""
    n = df.groupby("event_id").size()
    return {f"HR@{k}": float(np.minimum(k, n).div(n).mean()) for k in ks}


def summarize_seeds(results: list[dict]) -> pd.Series:
    """Moyenne ± écart-type sur les graines -> chaîne lisible pour le rapport."""
    d = pd.DataFrame(results)
    return d.mean().round(3).astype(str) + " ± " + d.std(ddof=1).round(3).astype(str)


# ------------------------------------------------- comparaison de 2 modèles
def mcnemar_test(hit_a: np.ndarray, hit_b: np.ndarray) -> dict:
    """Test de McNemar sur les succès HR@k par événement (version exacte binomiale)."""
    hit_a, hit_b = np.asarray(hit_a, bool), np.asarray(hit_b, bool)
    b = int((hit_a & ~hit_b).sum())   # A réussit, B échoue
    c = int((~hit_a & hit_b).sum())   # B réussit, A échoue
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return {"A_only": b, "B_only": c, "p_value": float(p)}


def paired_bootstrap(hit_a, hit_b, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Bootstrap apparié de la différence HR@k(A) - HR@k(B), rééchantillonnage des événements."""
    rng = np.random.default_rng(seed)
    d = np.asarray(hit_a, float) - np.asarray(hit_b, float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "IC95": (float(lo), float(hi)), "p_value": float(min(p, 1.0))}


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 1) -> dict:
    """Test de Diebold–Mariano : H0 = les deux prévisions ont la même précision.

    e1, e2 : erreurs de prévision ; power=1 -> perte absolue (MAE), 2 -> perte quadratique.
    Variance de long terme avec h-1 autocovariances (Newey–West rectangulaire) +
    correction de Harvey–Leybourne–Newbold.
    """
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    dbar = d.mean()
    gamma = [np.cov(d[k:], d[:n - k], bias=True)[0, 1] if k else d.var() for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"DM": float(stat), "p_value": float(p), "mean_loss_diff": float(dbar)}
