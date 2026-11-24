"""Réseau de coordination entre canaux Telegram (sujet I.5), méthode de Pacheco et al. [A2].

Étapes :
 1. traits j = (crypto c, floor(tau / Delta))            -> « avoir pompé c pendant l'intervalle »
 2. matrice biparti canal x trait pondérée TF-IDF :  A_uj = tf_uj * log(|U| / df_j)
 3. projection canal-canal :  W_uv = cos(A_u, A_v)
 4. filtrage : on garde les arêtes au-dessus du quantile 99,5 %
 5. communautés : Louvain (Blondel et al. 2008), qui maximise la modularité Q
 6. modèle nul : on permute les dates 1 000 fois -> p-valeurs Monte-Carlo
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def bipartite_tfidf(ev: pd.DataFrame, delta_hours: float, ts_col: str = "timestamp"):
    """Matrice A (canaux x traits) TF-IDF. tf = nb de fois où le canal a le trait ; df = nb de canaux qui l'ont."""
    # numéro de l'intervalle floor(tau / Delta), calculé en durée depuis 1970 (indépendant de l'unité interne)
    bucket = ((ev[ts_col] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=delta_hours)).astype(str)
    trait = ev["coin"] + "@" + bucket
    tf = pd.crosstab(ev["canal"], trait)                     # |U| x |J|
    U = tf.shape[0]
    df_j = (tf > 0).sum(axis=0)
    idf = np.log(U / df_j)
    A = tf * idf                                             # un trait partagé par TOUS les canaux a un poids 0
    return A


def cosine_projection(A: pd.DataFrame) -> pd.DataFrame:
    X = A.values.astype(float)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    Xn = X / n
    W = Xn @ Xn.T
    np.fill_diagonal(W, 0)
    return pd.DataFrame(W, index=A.index, columns=A.index)


def upper_values(W: pd.DataFrame) -> np.ndarray:
    iu = np.triu_indices(len(W), 1)
    return W.values[iu]


def filtered_graph(W: pd.DataFrame, q: float = 0.995, positive_only: bool = True):
    """Arêtes avec W_uv > quantile q (calculé sur les paires de poids > 0 si positive_only)."""
    vals = upper_values(W)
    base = vals[vals > 0] if positive_only else vals
    thr = np.quantile(base, q) if len(base) else np.inf
    G = nx.Graph()
    iu = np.triu_indices(len(W), 1)
    for i, j in zip(*iu):
        w = W.values[i, j]
        if w > thr:
            G.add_edge(W.index[i], W.index[j], weight=float(w))
    return G, thr


def louvain(G: nx.Graph, seed: int = 0):
    """Louvain : fusionne gloutonnement les nœuds pour augmenter Q = (1/2m) sum_ij [A_ij - k_i k_j / 2m] 1{c_i = c_j}."""
    if G.number_of_edges() == 0:
        return [], np.nan
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    Q = nx.community.modularity(G, comms, weight="weight")
    return comms, Q


def permute_dates(ev: pd.DataFrame, rng) -> pd.DataFrame:
    """Modèle nul : on garde (canal, crypto) mais on redistribue les dates au hasard.

    Cela casse la synchronisation entre canaux tout en gardant leur activité et leurs cryptos préférées.
    """
    out = ev.copy()
    perm = rng.permutation(len(ev))
    out["timestamp"] = ev["timestamp"].iloc[perm].to_numpy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out


def null_model(ev: pd.DataFrame, delta_hours: float, W_obs: pd.DataFrame, thr_obs: float,
               B: int = 1000, seed: int = 0) -> dict:
    """p-valeurs Monte-Carlo : p = (1 + #{stat_null >= stat_obs}) / (B + 1)."""
    rng = np.random.default_rng(seed)
    obs_vals = upper_values(W_obs)
    n_edges_obs = int((obs_vals > thr_obs).sum())
    exceed = np.zeros_like(obs_vals)     # pour chaque paire : nb de fois où W_null >= W_obs
    n_edges_null, max_null = [], []
    for _ in range(B):
        Wn = cosine_projection(bipartite_tfidf(permute_dates(ev, rng), delta_hours))
        Wn = Wn.reindex(index=W_obs.index, columns=W_obs.index, fill_value=0)
        v = upper_values(Wn)
        exceed += v >= obs_vals
        n_edges_null.append(int((v > thr_obs).sum()))
        max_null.append(v.max())
    p_pair = (1 + exceed) / (B + 1)
    return {"n_edges_obs": n_edges_obs, "n_edges_null": np.array(n_edges_null),
            "p_n_edges": (1 + np.sum(np.array(n_edges_null) >= n_edges_obs)) / (B + 1),
            "max_null": np.array(max_null), "p_pair": p_pair}


def copump_matrix(ev: pd.DataFrame) -> pd.DataFrame:
    """Vérité terrain : nombre de pumps (pump_id) que deux canaux ont relayés ensemble."""
    M = pd.crosstab(ev["canal"], ev["pump_id"]).clip(upper=1)
    C = (M @ M.T).to_numpy(copy=True)
    np.fill_diagonal(C, 0)
    return pd.DataFrame(C, index=M.index, columns=M.index)
