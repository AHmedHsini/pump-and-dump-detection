"""Modèles d'apprentissage automatique pour classer les candidats (sujet II.B).

Modèles : régression logistique, forêt aléatoire, XGBoost, LightGBM.
Déséquilibre (≈0,5 % de positifs) traité par :
  - "weight"   : pondération des classes
  - "undersample" : sous-échantillonnage des négatifs (dans l'entraînement seulement)
  - "softmax"  : perte softmax PAR ÉVÉNEMENT (XGBoost, objectif personnalisé)
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import evaluate


def split_xy(df: pd.DataFrame, cols: list[str], split: str):
    d = df[df.split == split]
    return d[cols].values.astype(np.float32), d["label"].values, d["event_id"].values


def undersample(X, y, e, ratio: int = 20, seed: int = 0):
    """Garde tous les positifs et `ratio` négatifs tirés au hasard par événement."""
    rng = np.random.default_rng(seed)
    keep = []
    for ev in np.unique(e):
        idx = np.where(e == ev)[0]
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        keep.extend(pos)
        keep.extend(rng.choice(neg, size=min(ratio, len(neg)), replace=False))
    keep = np.sort(np.array(keep))
    return X[keep], y[keep], e[keep]


# --------------------------------------------------------------- fabriques
def make_model(name: str, params: dict, seed: int, imbalance: str = "weight"):
    w = "balanced" if imbalance == "weight" else None
    if name == "LR":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=params.get("C", 1.0), class_weight=w,
                                                max_iter=2000, random_state=seed))
    if name == "RF":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=params.get("n_estimators", 200),
                                                    max_depth=params.get("max_depth", 10),
                                                    min_samples_leaf=params.get("min_samples_leaf", 5),
                                                    class_weight="balanced_subsample" if w else None,
                                                    n_jobs=-1, random_state=seed))
    if name == "XGB":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=params.get("n_estimators", 300),
                                 max_depth=params.get("max_depth", 4),
                                 learning_rate=params.get("learning_rate", 0.05),
                                 subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                 scale_pos_weight=params.get("spw", 190) if w else 1.0,
                                 eval_metric="aucpr", random_state=seed, n_jobs=-1,
                                 tree_method="hist")
    if name == "LGBM":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=params.get("n_estimators", 200),
                                  num_leaves=params.get("num_leaves", 7),
                                  min_child_samples=params.get("min_child_samples", 50),
                                  learning_rate=params.get("learning_rate", 0.05),
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  class_weight=w, random_state=seed, verbose=-1, n_jobs=-1)
    raise ValueError(name)


# Petites grilles : avec ~100 événements de validation, des modèles simples
# et régularisés généralisent mieux (les gros arbres sur-apprennent vite).
GRIDS = {
    "LR": {"C": [0.01, 0.1, 1.0]},
    "RF": {"max_depth": [4, 8], "min_samples_leaf": [20, 100]},
    "XGB": {"max_depth": [2, 3], "n_estimators": [100, 300], "spw": [10, 190]},
    "LGBM": {"num_leaves": [4, 7], "min_child_samples": [50, 200]},
}


def _grid(name):
    g = GRIDS[name]
    keys = list(g)
    for vals in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))


# ------------------------------------------- XGBoost avec softmax par événement
def _softmax_obj(group_ids):
    """Objectif personnalisé : L = - sum_i log( exp(s(c*_i)) / sum_{c in C_i} exp(s(c)) ).

    Gradient pour le candidat c de l'événement i : p_c - y_c ; hessienne : p_c (1 - p_c).
    """
    groups = pd.Series(group_ids)

    def obj(preds, dtrain):
        y = dtrain.get_label()
        s = pd.Series(preds)
        s_max = s.groupby(groups.values).transform("max")
        ex = np.exp(s - s_max)
        p = (ex / ex.groupby(groups.values).transform("sum")).values
        grad = p - y
        hess = np.maximum(p * (1 - p), 1e-6)
        return grad, hess
    return obj


def fit_xgb_softmax(X, y, e, params, seed):
    import xgboost as xgb
    dtrain = xgb.DMatrix(X, label=y)
    booster = xgb.train({"max_depth": params.get("max_depth", 4), "eta": params.get("learning_rate", 0.05),
                         "subsample": 0.8, "colsample_bytree": 0.8, "seed": seed, "tree_method": "hist",
                         "nthread": -1},
                        dtrain, num_boost_round=params.get("n_estimators", 300), obj=_softmax_obj(e))

    class Wrapper:  # interface commune : predict_score(X)
        def __init__(self, b):
            self.booster = b

        def predict_score(self, X):
            return self.booster.predict(xgb.DMatrix(X), output_margin=True)
    return Wrapper(booster)


def predict_score(model, X):
    if hasattr(model, "predict_score"):
        return model.predict_score(X)
    return model.predict_proba(X)[:, 1]


def fit(name, params, Xtr, ytr, etr, seed, imbalance):
    if imbalance == "undersample":
        Xtr, ytr, etr = undersample(Xtr, ytr, etr, seed=seed)
    if imbalance == "softmax":
        if name != "XGB":
            raise ValueError("softmax par événement implémenté pour XGB")
        return fit_xgb_softmax(Xtr, ytr, etr, params, seed)
    m = make_model(name, params, seed, imbalance)
    m.fit(Xtr, ytr)
    return m


def tune_and_test(df, cols, name, imbalance="weight", seeds=(0, 1, 2, 3, 4), metric="HR@10"):
    """1) choisit les hyperparamètres sur la VALIDATION (graine 0),
    2) ré-entraîne avec chaque graine, 3) évalue UNE fois sur le TEST."""
    Xtr, ytr, etr = split_xy(df, cols, "train")
    Xva, yva, eva = split_xy(df, cols, "valid")
    Xte, yte, ete = split_xy(df, cols, "test")

    best, best_val = None, -1
    for p in _grid(name):
        m = fit(name, p, Xtr, ytr, etr, 0, imbalance)
        v = evaluate(eva, yva, predict_score(m, Xva))[metric]
        if v > best_val:
            best, best_val = p, v

    test_res, scores = [], []
    for s in seeds:
        m = fit(name, best, Xtr, ytr, etr, s, imbalance)
        sc = predict_score(m, Xte)
        test_res.append(evaluate(ete, yte, sc))
        scores.append(sc)
    return {"model": name, "imbalance": imbalance, "best_params": best, "valid_" + metric: best_val,
            "test_runs": test_res, "test_scores_mean": np.mean(scores, axis=0), "last_model": m}
