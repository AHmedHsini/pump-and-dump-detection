# Partie II — Modélisation (semaines 3 à 6)

Objectif : **détecter** et **prédire** (objectifs O4, O5, O6 du sujet), avec le protocole obligatoire :
découpage chronologique (train < 2021-01-19 ≤ valid < 2021-05-10 ≤ test), variables calculables à τ − 1 h,
hyperparamètres choisis sur la validation, test utilisé une seule fois, 5 graines.

| notebook | sujet | méthodes | responsable (sujet) |
|---|---|---|---|
| `05_arima_garch` | II.A.1 | ADF, KPSS, Ljung–Box, ARMA–GARCH(1,1)-Student | E3 |
| `06_detection_cusum` | II.A.2-3 | CUSUM (seuil par ARL₀), Isolation Forest | E4 |
| `07_machine_learning_xai` | II.B | régression logistique, Random Forest, XGBoost, LightGBM, déséquilibre, SHAP (famille B : `download_data.py --full`) | E1 (données), E5 |
| `08_deep_learning_snn` | II.C | DNN, LSTM, GRU, TCN, SNN (PyTorch), ablations, cold start, SNN_S | E6 |
| `../../reproduction_tf1/` | II.C.2 | SNN original de [A1] en TensorFlow 1 (environnement séparé) | E6 |
| `09_bonus_prevision_btc` | II.D | ARIMA, SARIMA, ARIMAX + VADER, LSTM, Chronos, Diebold–Mariano | E2 |
| `verif_complementaires.py` | II.B | référence « plus petite capitalisation d'abord », bootstrap groupé par pump, aucun pump à cheval sur deux découpages (sans réentraînement ; lancer après 07) | E5 |
| `10_demo_evenement_rejoue` | validation (sem. 7) | un pump rejoué heure par heure : alarmes + classement à τ − 1 h | toute l'équipe |

Résultats (à la racine du projet) : `results/partie2_modelisation/figures` et `.../tables`.
Lancer seulement cette partie : `python run_all.py --no-download --partie 2` (le 08 utilise les scores du 07 : lancer 07 avant 08).
