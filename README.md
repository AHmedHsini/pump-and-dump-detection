# Détection et prédiction des schémas « Pump-and-Dump » sur les cryptomonnaies

Projet mathématiques, Spécialité Infini, 2026–2027. Séries temporelles, apprentissage automatique, apprentissage profond et explicabilité.

Références : [A1] Hu et al., *Sequence-based target coin prediction for cryptocurrency pump-and-dump*, SIGMOD 2023 ;
[A2] Pacheco et al., *Uncovering coordinated networks on social media*, ICWSM 2021.

## Installation (VS Code) — Python 3.11 ou 3.12 (testé : 3.12.10)

```bash
python -m venv .venv          # Windows : py -3.12 -m venv .venv
# Windows :      .venv\Scripts\activate
# macOS/Linux :  source .venv/bin/activate
pip install -r requirements.txt
```

Avec conda : `conda env create -f environment.yml && conda activate pumpdump`. Installer les extensions **Python** et **Jupyter** de VS Code.
Ne pas copier un `.venv` d'une autre machine : il pointe vers le Python de cette machine. Le recréer.
Windows : PyTorch installe des fichiers à chemin très long. Si `pip` échoue avec « Windows Long Path support », cloner
le dépôt dans un dossier court (ex. `C:\Users\<nom>\pdc`) ou activer les chemins longs de Windows.

**Environnement séparé pour la reproduction TensorFlow 1 de [A1]** (Python 3.7, TF 1.15) : il faut **conda** (Anaconda ou
Miniconda). `run_all.py` trouve l'environnement `snn_tf1` ou le crée depuis `reproduction_tf1/environment_tf1.yml` ; on peut
aussi indiquer son Python avec la variable `TF1_PYTHON`. Il n'est jamais mélangé avec le `.venv`.

## Exécution — une seule commande

```bash
python run_all.py        # = make all (Windows : lancer_tout.bat fait pip install puis cette commande)
```

`make all` appelle exactement `python run_all.py` : les deux commandes sont identiques. Étapes, dans l'ordre :

| étape | ce qu'elle fait | sorties |
|---|---|---|
| `data` | `data/download_data.py --full` : dépôt [A1] + chandeliers Binance de **tous** les candidats (famille B) | `data/` (non versionné) |
| `tf1` | `reproduction_tf1/run_tf1.py` dans l'environnement conda `snn_tf1` (SNN_S, SNN, DNN de [A1], graines 0 à 4, époque 30) | `08b_snn_tf1.csv` (moyenne ± écart-type), `08b_snn_tf1_par_graine.csv` |
| `mapping` | `reproduction_tf1/extract_coin_mapping.py` (table crypto → ligne de `wv_embedding.pkl`) | `data/raw/coin2id_a1.csv` |
| `notebooks` | les 11 notebooks 00 … 10, exécutés en place | `results/partie1_expertise`, `results/partie2_modelisation` |
| `figures` | copie des figures citées par `rapport_latex/main.tex` | `rapport_latex/figures/` |

Toute étape en échec (téléchargement réseau, Google Drive, environnement TF1 absent, notebook en erreur, donnée requise
manquante) **arrête la chaîne avec un message clair et un code de sortie 1** : les sorties versionnées ne peuvent pas
masquer une étape manquante.

### Pour le jury : ce qui a été vérifié et comment refaire

**Exécution vérifiée** (29/11/2026, clone neuf du dépôt, Windows 11, CPU, Python 3.12.10) : `python run_all.py` → code de
sortie 0 en 78 min, 23 tests réussis. Trois prérequis étaient **déjà en place** avant cette commande :
1. les deux archives de [A1] `reproduction_tf1/train.tar.gz` (2,2 Go) et `test.tar.gz` (1,0 Go), copiées à la main ;
2. l'environnement conda `snn_tf1` existant (non recréé par la commande) ;
3. les modèles TF1 SNN_S, SNN et DNN déjà entraînés (graine 0, 30 époques, même configuration, marqueur
   `ckpt_<modèle>/ENTRAINEMENT_OK`), entraînés juste avant avec les mêmes commandes que `run_tf1.py`.

Cette exécution a donc **évalué** les modèles TF1 (61 min) **sans les ré-entraîner**. Le reste (téléchargement complet,
table `coin2id_a1.csv`, 11 notebooks, figures) a été refait par la commande.

**Puis les 5 graines TF1** (29–30/11/2026, même machine) : `python reproduction_tf1/run_tf1.py` (avec le Python de
`snn_tf1`) a entraîné les graines 1 à 4 des trois modèles et évalué les 15 exécutions (graine 0 réutilisée après
vérification : mêmes données, réglages et code d'évaluation ; ses scores sont identiques à ceux d'avant) en ≈ 10 h,
3 exécutions en parallèle. `python run_all.py` a ensuite été relancé en entier (code de sortie 0) : l'étape `tf1` relit
alors les résultats en cache.

**Refaire depuis zéro** (sans ces prérequis) :
1. Installer Python 3.12 et **conda** (Miniconda suffit), créer le `.venv` (section Installation).
2. Archives de [A1] : `run_all.py` les télécharge avec `gdown`. Si Google Drive refuse (quota, réseau lent : 3,2 Go),
   les télécharger à la main dans un navigateur :
   - train : https://drive.google.com/file/d/1u2Ichky12k-ZTHDhqgFLM5WzlH26JnKa/view → `reproduction_tf1/train.tar.gz`
   - test : https://drive.google.com/file/d/1slLs-OqMqzLHrmvzbf8xlyP2zzDpIk1R/view → `reproduction_tf1/test.tar.gz`

   (noms exacts ; le script les décompresse lui-même et ne les retélécharge pas).
3. `python run_all.py` : crée `snn_tf1` si besoin, entraîne les 3 modèles TF1 × 5 graines (≈ 10 h sur CPU avec
   3 exécutions en parallèle, `TF1_JOBS` ; une interruption se reprend en relançant la commande), puis données (durée selon le réseau : ≈ 7 900 fichiers mensuels
   Binance), notebooks (≈ 20 min) et figures.

**Sans conda / sans refaire TF1** (vérifier tout le reste, avec le tableau TF1 versionné `08b_snn_tf1.csv`) : placer
les deux archives comme au point 2, puis
```bash
python reproduction_tf1/run_tf1.py --prepare-only     # avec le Python du .venv : clone [A1] + décompression, sans TensorFlow
python run_all.py --steps data mapping notebooks figures
```

**Graines.** Partout où il y a de l'aléa (notebooks 06 à 09 et reproduction TF1 de [A1]) : 5 graines (0 à 4),
moyenne ± écart-type (écart-type d'échantillon). Résultats TF1 par graine : `08b_snn_tf1_par_graine.csv`.

```bash
python run_all.py --no-download              # tout sauf le téléchargement (données déjà présentes)
python run_all.py --steps tf1 mapping        # seulement certaines étapes (aussi : make tf1, make mapping, make notebooks…)
python run_all.py --partie 1                 # seulement les notebooks de la Partie I
python run_all.py --only 07 08               # seulement certains notebooks
```

Pour tester un notebook : l'ouvrir dans VS Code, choisir le noyau `.venv`, **Run All**.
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
| Classement de la crypto ciblée (II.B) | **Choix sur la validation** : RF et XGBoost ex æquo (HR@10 = 0,56), LightGBM 0,34 → modèle retenu RF, **test : 0,595 ± 0,017**. **Constat a posteriori sur le test** : meilleur HR@10 observé = LightGBM 0,619 ± 0,019 (puis RF 0,595, XGBoost 0,589). McNemar LightGBM vs XGBoost p = 0,19 (paire choisie sur le test, comparaison exploratoire) : pas de différence significative détectée — [A1] RF : 0,537 ; hasard : 0,036 |
| Deep learning (II.C) | meilleur réseau **SNNₛ** (embedding de mots [A1]) : HR@10 = 0,478 ; cibles jamais vues : 0,133 (SNN 0,061, XGB 0,418). Code original [A1] (TF1, 5 graines, époque 30) : SNNₛ 0,585 ± 0,022, SNN 0,333 ± 0,040, DNN 0,498 ± 0,030 (publié : 0,623 / 0,596) |
| Détection en temps réel (II.A) | CUSUM sur rendements (choisi et réglé sur 290 pumps de calibration, gelé) : sur 41 pumps de test, 24 % détectés avant τ − 1 h (avance médiane 23 h), 2,5 fausses alarmes / mois ; par hasard : 22 % ⇒ +2,5 pts, non significatif (p = 0,41). Alarmes datées à la clôture des bougies |
| Prévision BTC 48 h (II.D) | aucun modèle ne bat le naïf (Diebold–Mariano) ; Chronos zero-shot significativement moins bon (p = 0,017) |

Détails et interprétation : `GUIDE_EXPLICATION.md` et les notebooks.

## Tests automatiques (`tests/`)

```bash
python -m pytest -q tests        # ou : make test   (50 tests, < 30 s, sans données)
```
Ils vérifient les règles du protocole : **aucune fuite temporelle** (on modifie violemment tout ce qui suit τ − 1 h et
les variables ne doivent pas bouger), découpage chronologique aux bonnes dates, calcul de HR@k et départage
aléatoire des ex-æquo, CUSUM, Diebold–Mariano, horodatage des alarmes à la clôture des bougies, arrêt de `run_all.py` en cas d'échec, refus de tout pickle non numpy (`wv_embedding.pkl`), et, par volet :
pipeline de données et appariement des candidats (E1), étude d'événement, stationnarité et ARMA–GARCH (E3),
réseau de coordination et calibration du CUSUM (E4).

## Protocole (obligatoire)

- Découpage **chronologique** : entraînement < 2021-01-19 ≤ validation < 2021-05-10 ≤ test.
- Toute variable de l'événement *i* est calculable à τᵢ − 1 h.
- Hyperparamètres choisis sur la validation ; test utilisé une seule fois ; 5 graines (moyenne ± écart-type).

## Éthique

Outil de **surveillance** et de protection des investisseurs ; l'utiliser pour participer à un pump-and-dump est interdit.
Canaux **anonymisés** (`C001`…) dans tous les affichages. Données de [A1] (sans licence) non redistribuées : chacun les télécharge.
`PUMP_DEMO=1` remplace Binance par des données **simulées** pour tester le code hors ligne : ne jamais mettre ces résultats dans le rapport.
