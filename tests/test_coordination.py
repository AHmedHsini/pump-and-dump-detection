"""Réseau de coordination (sujet I.5, méthode de [A2]) et calibration du CUSUM par l'ARL0 (sujet II.A.2).

Exemples construits à la main : on connaît la bonne réponse avant de lancer le code.
"""
import numpy as np
import pandas as pd
import pytest

from src import coordination, ts_models

T0 = pd.Timestamp("2021-03-01 00:00", tz="UTC")


def _ev(lignes):
    """lignes = [(canal, crypto, heures après T0, pump_id), ...] -> journal d'annonces."""
    df = pd.DataFrame(lignes, columns=["canal", "coin", "h", "pump_id"])
    df["timestamp"] = T0 + pd.to_timedelta(df.pop("h"), unit="h")
    return df


# ---------------------------------------------------------------- 1. traits et TF-IDF
def test_trait_partage_par_tous_les_canaux_a_un_poids_nul():
    ev = _ev([("a", "XYZ", 0, 1), ("b", "XYZ", 0, 1), ("c", "XYZ", 0, 1),   # pump géant relayé partout
              ("a", "ABC", 5, 2), ("b", "ABC", 5, 2)])                       # trait rare : 2 canaux sur 3
    A = coordination.bipartite_tfidf(ev, delta_hours=1)
    assert A.shape == (3, 2)
    trait_partout = [j for j in A.columns if j.startswith("XYZ@")][0]
    trait_rare = [j for j in A.columns if j.startswith("ABC@")][0]
    assert (A[trait_partout] == 0).all()                                     # idf = log(3/3) = 0
    assert A.loc["a", trait_rare] == pytest.approx(np.log(3 / 2))            # tf = 1, idf = log(3/2)
    assert A.loc["c", trait_rare] == 0


def test_meme_intervalle_delta_meme_trait_sinon_traits_differents():
    ev = _ev([("a", "XYZ", 0.1, 1), ("b", "XYZ", 0.9, 1),                    # même heure [0 h, 1 h)
              ("c", "XYZ", 1.1, 2)])                                         # heure suivante
    A1 = coordination.bipartite_tfidf(ev, delta_hours=1)
    assert A1.shape[1] == 2
    A24 = coordination.bipartite_tfidf(ev, delta_hours=24)                   # Δ = 24 h : un seul intervalle
    assert A24.shape[1] == 1


# ---------------------------------------------------------------- 2. projection cosinus
def test_cosinus_vaut_1_pour_des_canaux_synchrones_et_0_sans_trait_commun():
    ev = _ev([("a", "XYZ", 0, 1), ("b", "XYZ", 0, 1), ("a", "ABC", 10, 2), ("b", "ABC", 10, 2),
              ("c", "DEF", 20, 3), ("d", "GHI", 30, 4)])
    W = coordination.cosine_projection(coordination.bipartite_tfidf(ev, delta_hours=1))
    assert W.loc["a", "b"] == pytest.approx(1.0)
    assert W.loc["a", "c"] == 0 and W.loc["c", "d"] == 0
    assert np.allclose(W.values, W.values.T)                                 # symétrique
    assert (np.diag(W.values) == 0).all()                                    # pas de boucle canal -> lui-même
    assert W.values.min() >= 0 and W.values.max() <= 1 + 1e-12               # TF-IDF >= 0 donc W dans [0, 1]


def test_canal_sans_trait_informatif_ne_fait_pas_planter_le_cosinus():
    # tous les traits de "c" sont partagés par tout le monde -> ligne nulle (norme 0)
    ev = _ev([("a", "XYZ", 0, 1), ("b", "XYZ", 0, 1), ("c", "XYZ", 0, 1), ("a", "ABC", 5, 2), ("b", "ABC", 5, 2)])
    W = coordination.cosine_projection(coordination.bipartite_tfidf(ev, delta_hours=1))
    assert np.isfinite(W.values).all()
    assert (W.loc["c"] == 0).all()


# ---------------------------------------------------------------- 3. filtrage et Louvain
def test_filtrage_ne_garde_que_les_arêtes_au_dessus_du_quantile():
    noms = list("abcd")
    W = pd.DataFrame(0.0, index=noms, columns=noms)
    for (u, v), w in {("a", "b"): 0.9, ("a", "c"): 0.2, ("b", "d"): 0.3, ("c", "d"): 0.1}.items():
        W.loc[u, v] = W.loc[v, u] = w
    G, thr = coordination.filtered_graph(W, q=0.5)                           # seuil = médiane des poids > 0
    assert thr == pytest.approx(0.25)
    assert {frozenset(e) for e in G.edges} == {frozenset("ab"), frozenset("bd")}
    assert all(d["weight"] > thr for *_, d in G.edges(data=True))


def test_louvain_trois_paires_isolees_donne_trois_communautes_et_Q_deux_tiers():
    # c'est la structure du rapport au quantile 99,5 % : 3 arêtes, 6 canaux, 3 communautés, Q = 0,67
    import networkx as nx
    G = nx.Graph()
    G.add_weighted_edges_from([("a", "b", 1.0), ("c", "d", 1.0), ("e", "f", 1.0)])
    comms, Q = coordination.louvain(G)
    assert sorted(map(sorted, comms)) == [["a", "b"], ["c", "d"], ["e", "f"]]
    assert Q == pytest.approx(2 / 3)                                         # 3 x [1/3 - (1/3)^2]


def test_louvain_sans_arete_ne_plante_pas():
    import networkx as nx
    comms, Q = coordination.louvain(nx.Graph())
    assert comms == [] and np.isnan(Q)


# ---------------------------------------------------------------- 4. modèle nul
def test_permutation_garde_quoi_et_qui_mais_melange_quand():
    ev = _ev([("a", "XYZ", 0, 1), ("b", "ABC", 7, 2), ("c", "DEF", 13, 3), ("a", "GHI", 40, 4)])
    out = coordination.permute_dates(ev, np.random.default_rng(0))
    assert (out[["canal", "coin"]].values == ev[["canal", "coin"]].values).all()
    assert sorted(out["timestamp"]) == sorted(ev["timestamp"])               # mêmes dates, autre ordre
    assert str(out["timestamp"].dt.tz) == "UTC"
    assert len(ev) == 4 and ev["timestamp"].iloc[0] == T0                    # l'original n'est pas modifié


def _journal_coordonne(n_rounds=12, seed=0):
    """3 paires de canaux qui pompent ensemble (même crypto, même heure) + 4 canaux indépendants."""
    rng = np.random.default_rng(seed)
    lignes, pid = [], 0
    for r in range(n_rounds):
        for paire in (("a", "b"), ("c", "d"), ("e", "f")):
            pid += 1
            coin, h = f"C{rng.integers(30)}", float(rng.integers(0, 24 * 60))
            lignes += [(paire[0], coin, h, pid), (paire[1], coin, h + 0.2, pid)]
        for solo in "ghij":
            pid += 1
            lignes.append((solo, f"C{rng.integers(30)}", float(rng.integers(0, 24 * 60)), pid))
    return _ev(lignes)


def test_modele_nul_detecte_une_vraie_synchronisation():
    ev = _journal_coordonne()
    W = coordination.cosine_projection(coordination.bipartite_tfidf(ev, delta_hours=1))
    # seuil fixé à la main : ici les 3 seules paires liées ont toutes W = 1, un quantile tomberait pile dessus
    thr = 0.5
    liees = {(W.index[i], W.index[j]) for i, j in zip(*np.triu_indices(len(W), 1)) if W.values[i, j] > thr}
    assert liees == {("a", "b"), ("c", "d"), ("e", "f")}
    B = 50
    res = coordination.null_model(ev, 1, W, thr, B=B, seed=0)
    assert res["p_n_edges"] == pytest.approx(1 / (B + 1))                    # aucune permutation n'en fait autant
    iu = np.triu_indices(len(W), 1)
    p = pd.Series(res["p_pair"], index=[(W.index[i], W.index[j]) for i, j in zip(*iu)])
    assert p[("a", "b")] == pytest.approx(1 / (B + 1))
    assert ((res["p_pair"] >= 1 / (B + 1)) & (res["p_pair"] <= 1)).all()     # une p-valeur Monte-Carlo n'est jamais 0


def test_modele_nul_ne_voit_rien_quand_les_dates_sont_deja_au_hasard():
    ev = coordination.permute_dates(_journal_coordonne(), np.random.default_rng(1))
    W = coordination.cosine_projection(coordination.bipartite_tfidf(ev, delta_hours=1))
    res = coordination.null_model(ev, 1, W, 0.0, B=50, seed=0)               # statistique : nb de paires liées
    assert res["p_n_edges"] > 0.05


# ---------------------------------------------------------------- 5. vérité terrain
def test_copump_compte_les_pumps_relayes_ensemble_une_seule_fois_par_pump():
    ev = _ev([("a", "XYZ", 0, 1), ("a", "XYZ", 0.5, 1),                      # "a" relaie deux fois le pump 1
              ("b", "XYZ", 0, 1), ("a", "ABC", 5, 2), ("b", "ABC", 5, 2), ("c", "DEF", 9, 3)])
    C = coordination.copump_matrix(ev)
    assert C.loc["a", "b"] == 2 and C.loc["b", "a"] == 2
    assert C.loc["a", "c"] == 0
    assert (np.diag(C.values) == 0).all()


# ---------------------------------------------------------------- 6. calibration du CUSUM (ARL0)
def test_arl0_croit_avec_le_seuil_et_les_queues_epaisses_le_raccourcissent():
    a = [ts_models.simulate_arl0(h, k=0.5, nu=5, n_sim=200, seed=0) for h in (2, 4, 6)]
    assert a[0] < a[1] < a[2]
    normale = ts_models.simulate_arl0(4, k=0.5, nu=1000, n_sim=400, seed=0)   # nu grand ~ loi normale
    student = ts_models.simulate_arl0(4, k=0.5, nu=3, n_sim=400, seed=0)
    assert student < normale


def test_calibrate_h_rend_le_plus_petit_seuil_qui_atteint_la_cible():
    h, table = ts_models.calibrate_h(target_arl0=100, k=0.5, nu=5, grid=np.arange(1.0, 8.01, 0.5), seed=0)
    assert table["ARL0"].iloc[-1] >= 100 and table["h"].iloc[-1] == h
    assert (table["ARL0"].iloc[:-1] < 100).all()                             # tous les seuils plus petits ratent la cible
