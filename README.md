# Détection et prédiction des schémas « Pump-and-Dump » sur les cryptomonnaies

Projet mathématiques, Spécialité Infini, 2026–2027. Séries temporelles, apprentissage automatique, apprentissage profond et explicabilité.

Références : [A1] Hu et al., *Sequence-based target coin prediction for cryptocurrency pump-and-dump*, SIGMOD 2023 ;
[A2] Pacheco et al., *Uncovering coordinated networks on social media*, ICWSM 2021.

## Installation (VS Code) — Python 3.11 ou 3.12 recommandé

```bash
python -m venv .venv
# Windows :      .venv\Scripts\activate
# macOS/Linux :  source .venv/bin/activate
pip install -r requirements.txt
```

Avec conda : `conda env create -f environment.yml && conda activate pumpdump`. Installer les extensions **Python** et **Jupyter** de VS Code.

## Exécution

```bash
python data/download_data.py --full  # données : dépôt [A1] + chandeliers Binance de TOUS les candidats (une fois, ~20 min)
python run_all.py --no-download      # exécute les 11 notebooks -> results/partie1_expertise, results/partie2_modelisation
python run_all.py --no-download --partie 1      # seulement la Partie I
python run_all.py --no-download --only 07 08    # seulement certains notebooks
```

Ou `make all`. Pour tester un notebook : l'ouvrir dans VS Code, choisir le noyau `.venv`, **Run All**.
`--full` est nécessaire pour la **famille B** de variables (rendements et volumes avant τ − 1 h, sujet II.B.1) : sans elle,
le notebook 07 affiche « variables de prix NON ajoutées » et les scores de classement sont plus bas.
`run_all.py` lance les notebooks avec **le Python qui l'exécute** (celui du `.venv`) : pas de risque de mauvais noyau.

## Organisation (comme le sujet : Partie I puis Partie II)

```
pump_dump_project/
├── notebooks/                      un notebook par tâche (exigence du sujet), rangés par partie
│   ├── partie1_expertise/          Partie I — Expertise du phénomène (semaines 1-2)
│   │   ├── 00_synthese_bibliographique.ipynb     I.1
│   │   ├── 01_statistiques_descriptives.ipynb    I.2
│   │   ├── 02_etude_evenement.ipynb              I.3
│   │   ├── 03_homogeneite_intra_canal.ipynb      I.4
│   │   └── 04_reseau_coordination.ipynb          I.5
│   └── partie2_modelisation/       Partie II — Modélisation (semaines 3-6)
│       ├── 05_arima_garch.ipynb                  II.A.1
│       ├── 06_detection_cusum.ipynb              II.A.2-3
│       ├── 07_machine_learning_xai.ipynb         II.B
│       ├── 08_deep_learning_snn.ipynb            II.C (PyTorch, ablations, SNN_S)
│       ├── 09_bonus_prevision_btc.ipynb          II.D
│       └── 10_demo_evenement_rejoue.ipynb        validation semaine 7
├── reproduction_tf1/               II.C.2 : SNN original de [A1] en TensorFlow 1 (environnement séparé)
├── results/
│   ├── partie1_expertise/{figures,tables}
│   └── partie2_modelisation/{figures,tables}
├── src/            code commun (données, variables, modèles, tests)
├── data/           download_data.py (+ données téléchargées, non versionnées)
├── run_all.py      exécute tout (ou --partie 1 / --partie 2)  ←  équivalent de « make all »
├── README.md · GUIDE_EXPLICATION.md · FORMULAIRE.md
└── requirements.txt · environment.yml · Makefile
```
Chaque dossier de partie a son propre `README.md` (tâches, méthodes, responsable E1–E6).

Chaque formule est accompagnée de : 📐 la formule, 📜 d'où elle vient, 🎯 pourquoi on l'utilise, 🔎 comment lire le résultat.
Chaque graphique est suivi de : 📊 comment le lire, 🧭 ce qu'on observe. Voir aussi `FORMULAIRE.md` et `GUIDE_EXPLICATION.md`.

`src/` : code réutilisable (chargement, variables, modèles, métriques, étude d'événement, réseau, sentiment, phrases d'interprétation automatiques).

## Résultats principaux (test chronologique, 5 graines)

| Question | Résultat |
|---|---|
| Classement de la crypto ciblée (II.B) | **LightGBM + famille B : HR@10 = 0,612 ± 0,018** (XGBoost 0,596, RF 0,591 ; McNemar LGBM vs XGB p = 0,26) — [A1] RF : 0,537 ; hasard : 0,036 |
| Deep learning (II.C) | meilleur réseau **SNNₛ** (embedding de mots [A1]) : HR@10 = 0,480 ; cibles jamais vues : 0,153 (SNN 0,061, XGB 0,418) |
| Détection en temps réel (II.A) | CUSUM sur rendements : 33 % des pumps détectés avant τ − 1 h (avance médiane 23 h) pour 2,6 fausses alarmes / mois ; par hasard : 22,5 % ⇒ gain réel +10,8 pts |
| Prévision BTC 48 h (II.D) | aucun modèle ne bat le naïf (Diebold–Mariano) ; Chronos zero-shot significativement moins bon (p = 0,017) |

Détails et interprétation : `GUIDE_EXPLICATION.md` et les notebooks.

## Tests automatiques (`tests/`)

```bash
python -m pytest -q tests        # ou : make test   (17 tests, < 10 s, sans données)
```
Ils vérifient les règles du protocole : **aucune fuite temporelle** (on modifie violemment tout ce qui suit τ − 1 h et
les variables ne doivent pas bouger), découpage chronologique aux bonnes dates, calcul de HR@k et départage
aléatoire des ex-æquo, CUSUM, Diebold–Mariano, et refus de tout pickle non numpy (`wv_embedding.pkl`).

## Protocole (obligatoire)

- Découpage **chronologique** : entraînement < 2021-01-19 ≤ validation < 2021-05-10 ≤ test.
- Toute variable de l'événement *i* est calculable à τᵢ − 1 h.
- Hyperparamètres choisis sur la validation ; test utilisé une seule fois ; 5 graines (moyenne ± écart-type).

## Éthique

Outil de **surveillance** et de protection des investisseurs ; l'utiliser pour participer à un pump-and-dump est interdit.
Canaux **anonymisés** (`C001`…) dans tous les affichages. Données de [A1] (sans licence) non redistribuées : chacun les télécharge.
`PUMP_DEMO=1` remplace Binance par des données **simulées** pour tester le code hors ligne : ne jamais mettre ces résultats dans le rapport.
