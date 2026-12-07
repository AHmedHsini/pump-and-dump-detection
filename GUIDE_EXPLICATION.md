# Guide d'explication — étape par étape (bech tefhem w tfasser lel prof)

> El projet tawa m'organisé **kif el sujet** : `notebooks/partie1_expertise/` (notebooks 00 → 04, Partie I) w `notebooks/partie2_modelisation/` (notebooks 05 → 10, Partie II). El sujet y9oul « un notebook par tâche dans `notebooks/` » : hedha 3lech houma dakhel `notebooks/`. Notebook wa7ed lkol tâche. Les résultats zeda m9assmin : `results/partie1_expertise/` w `results/partie2_modelisation/`.
> Kol formule fel notebooks m3aha 4 7ajet : 📐 el formule, 📜 mnin jet (auteur, 3am), 🎯 3lech nesta3mlouha, 🔎 kifech ta9ra el résultat.
> Kol graphe m3ah : 📊 kifech ta9rah, 🧭 chnowa nchoufou fih.
> Les phrases elli fihom 🧭 m3a des chiffres **yet'ktbou automatiquement** (`src/explain.py`) : ki tlanci 3al données mte3ek, el interprétation tetbaddel m3a el chiffres.
> `FORMULAIRE.md` = tableau fih kol formule w mnin jet, bech traja3hom 9bal el oral.

---

## 0. Kifech tlanci

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows
pip install -r requirements.txt
python data/download_data.py --full     # mara wa7da, lazem internet (~20 min) : prix mta3 les candidats lkol (famille B)
python run_all.py --no-download         # ylanci el 11 notebooks, y'affichi kol cellule
python run_all.py --no-download --partie 1   # Partie I barka
```
- Esta3mel **Python 3.11 wala 3.12**. Python 3.14 jdid barcha, w ba3dh les packages ma ykhdmouch m3ah.
- **Fel VS Code**, ki t7ell notebook : en haut à droite **Select Kernel** → khtar el Python mta3 `.venv`. Ken khtart kernel ghalet, awel cellule ta3tik message wadh7 (« Noyau incorrect… »). `run_all.py` ma 3andouch hal mochkla : yesta3mel dima el Python elli lanceh.
- Wa9t ta9ribi : 01, 03, 04 ~1 min kol wa7ed ; 07, 08 ~3 min ; 02 w 06 ~5–10 min ; 09 ~10–30 min (Chronos ytélécharger awel mara).
- Ma tenzelch **Ctrl+C** fel cmd w houwa yékhdem (ya9ta3 el programme).
- Ken t7eb notebook wa7ed : `python run_all.py --no-download --only 07`.

ℹ️ Notebooks **02, 05, 06, 09, 10** lazemhom les prix Binance. Jebt les fichiers elli télécharg'ithom fel PC mte3ek w lancithom 3al **données réelles**, ama 3la **~70 % mel fichiers** barka (el connexion m3a el PC t9as9set). Ki tlanci `python run_all.py --no-download` 3andek, les chiffres yetbaddlou chwaya (100 % des données) : **les chiffres elli fel rapport houma mta3 el run mte3ek.** Zeda, les données **à la minute** (anatomie de 20 pumps fel 02) ma kenouch 3andek ; `python data/download_data.py` el jdid yjibhom.

---

# PARTIE I — Expertise du phénomène (`notebooks/partie1_expertise/`)

## 00 — Synthèse bibliographique (I.1)
Notebook fih texte barka, yjaweb 3al 4 questions :
1. **Capitalisation moyenne** : sghira barcha → ma famma 7atta acheteur bech ybi3oulou (ma ynajmouch ya3mlou dump) ; kbira barcha → yelzem flous barcha bech tharrek el prix. Ya3ni ykhtarou crypto "fel woust".
2. **Homogénéité intra / hétérogénéité inter** : kol canal 3andou style mte3ou, w les canaux ykhtalfou bin ba3dhhom. Hedha yjustifi el modèle séquentiel.
3. **Cold start** : crypto jdida ma 3andhech embedding m'entraîné. [A1] y'utilisi **SkipGram** (embedding de mots) mta3 messages Telegram.
4. **MAR / MiCA** : MiCA (règlement UE 2023/1114) : **art. 91** ymanna3 el manipulation, w **art. 92** y'obligi les plateformes ykechfou w y'signaliw (STOR). El projet mte3na howa "système de détection" mta3 art. 92.

## 01 — Statistiques descriptives (I.2) ✅ données réelles
| résultat | valeur |
|---|---|
| lignes / canaux / cryptos | 1 335 / 108 / 277 |
| pumps réels (`pump_id`) | 713 ([A1] : 709) — 38 % relayés par plusieurs canaux |
| Binance / paire BTC | 75 % / 91 % |
| heure la plus fréquente | 17 h UTC (35 %) |
| **KS** capitalisation | D = 0,47, p ≈ 10⁻¹⁷³ ; médiane 13,7 M$ (cibles) vs 77,3 M$ |

**Correction importante** : `session_id` **mech** identifiant mta3 pump partagé bin les canaux, houwa numéro de session **interne lel canal** (fel code mta3 [A1]). Donc 3malt `pump_id` = même crypto + même plateforme + même heure (arrondie). Ken el prof yes2el 3al session_id, hedhi el réponse.

**KS en une phrase** : nqarnou zouz fonctions de répartition ; D = akbar écart vertical binhom ; p sghira → les cibles mech random.

### 📦 Pipeline de données w jeu de classement II.B.1 (E1 : Anas Arifa)
- **Téléchargement (`data/download_data.py`)** :
  - Yjib les 7 fichiers utiles mel dépôt [A1] (`PD_logs_cleaned.txt`, métriques CoinGecko, embedding word2vec).
  - Mode `--full` : ykamel les chandeliers Binance 1h w 1m mta3 BTC w les candidats lkol bech nebniw el famille B (prix/volume avant $\tau - 1$ h).
  - Vérification automatique : tout échec réseau est tracé, bloquant en mode strict (`PUMP_STRICT=1`).
- **Construction des candidats (`src/data_loading.py:build_candidates`)** :
  - Pour chaque événement Binance/BTC à l'instant $\tau$, on prend les statistiques CoinGecko à $\tau - 3$ jours.
  - La vraie cible reçoit `label = 1` ; toutes les autres cryptos cotées ce jour-là reçoivent `label = 0` (~191 candidats par événement, 0,52 % de positifs).
  - Aucun doublon, aucune fuite temporelle : la cible n'est jamais présente deux fois.
- **Orchestration (`run_all.py` / `make all`)** :
  - Enchaîne de manière déterministe les 5 étapes : `data` → `tf1` → `mapping` → `notebooks` (00 à 10) → `figures`.
  - Contrôlé par les tests unitaires dans `tests/` (`test_data_pipeline.py`, `test_chaine.py`, `test_fuite_temporelle.py`).

## 02 — Étude d'événement (I.3) ✅ données réelles
- **Modèle de marché** $r_c = \alpha + \beta r_m + \varepsilon$ (Sharpe 1963, MacKinlay 1997) : nna7iw el partie elli jaya mel marché (BTC).
- **AR** = rendement − partie normale ; **CAR** = somme des AR 3la x heures 9bal τ − 1 h.
- **Student** (moyenne) + **Wilcoxon** (rangs, robuste lel valeurs extrêmes) : ken zouz y'rejetiw → résultat solide.
- Nqarnou m3a **9,5 %** mta3 [A1] pour x = 60 h.
- **z de volume** + **anatomie de 20 pumps à la minute** : gain max, temps jusqu'au pic, demi-vie du dump.
- **Résultats** (411 pumps) : β médian 0,96, R² médian 0,20 (les altcoins y'suiviw el BTC chwaya barka). **CAR(τ−60 h, τ−1 h) = +4,99 % en moyenne** (médiane +3,13 %), Student p = 7,6·10⁻¹³ w Wilcoxon p = 8,3·10⁻¹⁵ → **pré-pump significatif** (vs 9,5 % fel [A1], qui inclut la dernière heure et prend le rendement brut).
- El graphe CAAR : el courbe tetla3 chwaya b'chwaya, w **tsara3 fel ~10 sa3at e5rin** 9bal τ (CAR(6 h) = 2,45 %, ya3ni ness el effet fel 6 sa3at e5rin).
- Volume : 9bal τ − 1 h ta9riban normal, ya3ni el pré-pump yetchef akther fel **prix** men el volume horaire.

## 03 — Homogénéité intra-canal (I.4) ✅ données réelles
- Cosinus bin les profils standardisés mta3 les cibles ; $\bar S$ = moyenne par canal.
- **Permutation** (Fisher 1935) : nkhaltou les étiquettes de canal 10 000 fois.
- Résultat : canaux ≥ 5 cibles → $\bar S$ = 0,079 vs 0,022 sous H0, **p = 0,0002** ; même avec ≥ 3 cibles p = 0,03 → **significatif**, w robuste lel seuil.
- Heatmap : kol canal 3andou profil (ba3dhhom ykhtarou cryptos akbar, ba3dhhom asghar) → hétérogénéité inter-canaux.

## 04 — Réseau de coordination (I.5) ✅ données réelles
- **Trait** = (crypto, intervalle de temps Δ) ; matrice canaux × traits **TF-IDF** (trait rare = ywazen akther) ; **cosinus** bin les canaux ; filtre **99,5 %** ; **Louvain** (Blondel 2008) maximise la **modularité Q**.
- Résultats : 726 traits ; 8,5 % mel paires 3andhom trait commun ; au 99,5 % → 3 arêtes (noyau très coordonné).
- **Modèle nul** (1 000 permutations des dates) : p = 0,001 → coordination **réelle**.
- Comparaison m3a `pump_id` : **précision = 1** (kol arête = 2 canaux pompaw ensemble vraiment), rappel ≤ 10 % (seuil strict). Corrélation W vs co-pumps = 0,61.
- Sensibilité : Δ de 15 min à 24 h ybaddel chwaya barka.

# PARTIE II — Modélisation (`notebooks/partie2_modelisation/`)

## 05 — ARMA–GARCH (II.A.1) ✅ données réelles
- **ADF** (H0 = non stationnaire) w **KPSS** (H0 = stationnaire) : hypothèses opposées, nesta3mlouhom zouz bech nconfirmiw.
- **Ljung–Box** 3la $r_t$ (autocorrélation → ARMA) w 3la $r_t^2$ (effet ARCH → GARCH).
- **ARMA(p,q)** choisi b'**AIC** ; **GARCH(1,1)** (Bollerslev 1986) b'innovations **Student** (queues épaisses).
- α = réaction lel choc, β = mémoire, α+β = persistance, demi-vie = log 0,5 / log(α+β), ν sghir = valeurs extrêmes barcha.
- Diagnostic : Ljung–Box 3al résidus + **QQ-plot** (Student vs normale).
- **Résultats** (10 cibles) : ADF rejette la racine unitaire 10/10 ; KPSS **rejette** la stationnarité pour **PPT** (p = 0,017) → ADF w KPSS ma yetfe9ouch 3la PPT : stationnaire **9/10** bark, PPT b'réserve. Effet ARCH **8/10**, **ν médian = 3,0** (queues très épaisses), α+β médian **0,99**. **5/10 → α+β ≈ 1 (IGARCH)** : volatilité "intégrée", à citer comme limite. Ba3d el modèle, Ljung–Box ma y'l9ach effet ARCH fel **7/10**.

## 06 — CUSUM + Isolation Forest (II.A.2-3) ✅ données réelles (~70 %)
- **Horodatage** : bougie Binance mdétée b'heure d'ouverture t, ama close/volume ma ya3rafhomch 7ad ella à **t + 1 h** → signaux w alarmes mdétyin à la **clôture**. El bougie elli t7el à τ − 1 h tetsakker à τ → ma t'7sebch détection.
- Fenêtres (heure de disponibilité) : estimation (τ−30 j, τ−10 j], fausses alarmes [τ−10 j, τ−72 h), détection [τ−72 h, τ−1 h].
- **Calibration puis test** : 290 pumps avant 2021-05-10 (calibration) → ν médian, seuils h, choix de la méthode **gelés** ; 41 pumps après (test) → évaluation wa7da. 5 graines (ARL₀ simulé + Isolation Forest).
- **CUSUM** (Page 1954) : $S_t = \max(0, S_{t-1} + u_t - k)$ → y'accumuli les petits écarts répétés (achats d'initiés).
- **h calibré par ARL₀ = 720 h** (≈ 1 fausse alarme par mois), b'simulation Student.
- **Isolation Forest** (Liu 2008) : point anormal yet3azel b'9lil men coupures.
- Métriques : taux de détection, avance (sa3at 9bal τ), fausses alarmes par mois, w **détection par hasard** $1 - e^{-\lambda \cdot 71/24}$ (Poisson) : detector elli ysonni barcha y"détecti" kol chay b'hasard.
- **Résultats** : méthode retenue 3al calibration = **CUSUM rendement** (+4,0 pts). 3al test (41 pumps) : **24 %** détectés (avance médiane 23 h), 2,5 fausses alarmes/mois, hasard = 22 % → **+2,5 pts, non significatif** (binomial p = 0,41 ; IC95 détection [14 % ; 39 %]). **CUSUM volume** : 13,5 fausses alarmes/mois → a9al mel hasard. Variante **h empirique** w Isolation Forest : a9al mel hasard. 9dim (alarmes à l'ouverture, 60 pumps mkhaltin) kén +10,8 pts : **optimiste**, corrigé.
- **Message lel jury** : "taux de détection" wa7dou ygharrer ; lazem dima nqarnou bel hasard.

## 07 — ML + XAI (II.B) ✅ données réelles + famille B (prix Binance)
**Famille B** (prix/volume juste 9bal el pump) : rendements `ret_xh` w volumes standardisés `zvol_xh` 3la 1, 3, 6, 12, 24, 48, 60, 72 h + `volatility_72h` = **17 variables**, kol chay 7ated **τ − 1 h** (ma nchoufouch el mosta9bel). Couverture : candidats 100 %, cibles 98 %. Les 271 couples bla chandeliers → valeur neutre **0** (mech NaN : sinon el modèle yet3allem « mafamech data ⇒ cible », hedha *fuite par valeurs manquantes*).

| modèle | HR@1 | HR@10 (test, 5 graines) | HR@30 |
|---|---|---|---|
| Hasard | 0,004 | 0,036 | 0,107 |
| Heuristique « proche des cibles passées du canal » | 0,014 | 0,235 | 0,521 |
| Régression logistique | 0,051 | 0,456 | 0,719 |
| Random Forest | 0,159 | 0,595 ± 0,017 | 0,724 |
| XGBoost | 0,199 | 0,589 ± 0,019 | 0,775 |
| **LightGBM** | 0,148 | **0,619 ± 0,019** | 0,754 |
| XGBoost sous-échantillonné | **0,207** | 0,530 | **0,787** |
| XGBoost softmax par événement | 0,187 | 0,540 | 0,774 |
| [A1] LR / RF | 0,156 / 0,189 | 0,449 / 0,537 | 0,662 / 0,731 |

- B'famille B, el HR@10 mta3 LightGBM tla3 men **0,294 → 0,619** (×2,1 ; ablation fel notebook 07, 5 graines) : les prix 9bal el pump fihom signal (accumulation discrète mta3 les organisateurs). Taw **nghalbou [A1] RF (0,537)** w LR (0,449).
- **Zouz constats mafsoulin** : (1) **choix 3al validation** : RF w XGBoost ex æquo (0,56), LightGBM 0,34 → modèle retenu = **RF** (test : 0,595 ± 0,017), howa elli fel démo (notebook 10). (2) **constat a posteriori 3al test** : LightGBM 3andou a7sen HR@10 observé (0,619), ba3dou RF (0,595) w XGBoost (0,589). Ma n9oulouch "LightGBM w XGBoost houma a7sen zouz".
- Remarque honnête : 9bal correction mta3 el fuite par valeurs manquantes (NaN → 0), awel version kén 3andha HR@10 gonflé (**artefact** : "pas de données ⇒ cible"). El score hedheka ma tsajjalch fi 7atta fichier → ma n'9oulouhch b'ra9m. 9oulha lel jury : hedhi preuve elli el protocole sérieux.
- **McNemar LGBM vs XGB : p = 0,189** (comparaison **exploratoire** : el paire khtarha el notebook 3al **test** — awel zouz selon HR@10 mta3 score moyen 3al 5 graines : LGBM 0,636, XGB 0,604, RF 0,581) → **pas de différence significative détectée** (mech preuve d'équivalence : lazem test d'équivalence, ex. TOST). Bootstrap : +0,032, IC95 [−0,009 ; +0,074]. HR@1 : sous-échantillonnage y3awen (0,207) ama yfasad el HR@10.
- **SHAP** : top 3 = `log_market_cap_usd`, `log_hours_since_last_pump`, `log_volume_usd`. Effets positifs forts : `z_turnover`, `log_market_cap_btc`, `zvol_72h` (volume yetla3 3 jours 9bal) ; négatifs : `volatility_72h`, `zvol_60h`. Capitalisation kbira → score yahbet (kif KS) ; crypto pompée récemment → score ytla3 (re-pumps).
- **Waterfall** = explication mta3 alerte wa7da (local).

## 08 — Deep learning (II.C) ✅ données réelles
| modèle | HR@1 | HR@10 | HR@30 |
|---|---|---|---|
| DNN | 0,072 | 0,431 | 0,700 |
| LSTM | 0,074 | 0,436 | 0,688 |
| GRU | 0,084 | 0,444 | 0,703 |
| TCN | 0,089 | 0,407 | 0,691 |
| SNN | 0,079 | 0,414 | 0,676 |
| SNN sans position | 0,078 | 0,418 | 0,678 |
| SNN sans identité (cold start) | 0,077 | 0,476 | 0,690 |
| **SNNₛ (embedding de mots [A1])** | 0,066 | **0,478 ± 0,035** | 0,700 |
| [A1] TCN / SNN / SNNₛ | 0,256 / 0,260 / 0,277 | 0,573 / 0,596 / 0,623 | 0,770 / 0,797 / 0,823 |

- **SNN** : $\alpha_l = \text{softmax}(q_c^\top W e_l + p_{L-l})$. Kol candidat y'regardi el historique b'tari9tou. $p_{L-l}$ = biais selon l'ancienneté → **corrélation à saut**.
- **SNNₛ** : nafs el SNN, ama l'identité mta3 kol crypto ma tet3allemch : nest3mlou **`wv_embedding.pkl` mta3 [A1]** (vecteur word2vec appris 3al messages Telegram, **gelé**). El correspondance crypto → ligne (377 cryptos, `data/raw/coin2id_a1.csv`) tekhrjet men `train_sample.csv`/`test_sample.csv` mta3 [A1]. → **a7sen réseau : HR@10 = 0,480**, HR@30 = 0,704.
- **Cold start** (HR@10) : cibles connues ≈ 0,77–0,81 pour tous ; **cibles nouvelles : SNN 0,061 → SNNₛ 0,133 (×2,2)**, ama RF 0,31 w XGB 0,42 a7sen. Hedha bidhabt el message mta3 [A1] : el sens mta3 el klam (word embedding) y3awen 3al cryptos jdod, khater el vecteur mawjoud 7atta ken el crypto ma tpompatch 9bal.
- Na7ina l'identité (« SNN sans identité ») → 0,476 : b'637 événements d'entraînement, l'embedding d'identité y'sur-apprend.
- **[A1] a3la menna** 3al réseaux (SNNₛ 0,623) : houma 3andhom features de prix calculées 3al dataset mte3hom w meilleure époque choisie **3al test** (optimiste). **Reproduction TF1** (code original [A1], 5 graines, époque 30 fixée 9bal) : SNNₛ HR@10 = **0,585 ± 0,022** (0,589 b'meilleure époque 3al test) → a9al mel 0,623 publié (ken a7sen graine 0,621 t9arrbou) ; SNN 0,333 ± 0,040 (0,410 b'meilleure époque : el biais mta3 choix el époque wadh7a) ; DNN 0,498 ± 0,030. SNNₛ TF1 > SNNₛ PyTorch (0,478) ; m3a RF (0,595 ± 0,017) ta9riban kifkif (écart < 1 écart-type), w < LightGBM (0,619). Résultats fi `08b_snn_tf1.csv` (par graine : `08b_snn_tf1_par_graine.csv`).
- Conclusion honnête : **les arbres + famille B ≥ les réseaux** 3la hedha el volume de données.

## 09 — Bonus prévision BTC (II.D) ✅ données réelles (avec Chronos)
- ARIMA, **SARIMA** (saison 24 h), **ARIMAX** (sentiment **VADER** mta3 messages Telegram), **LSTM**, **Chronos** (modèle de fondation d'Amazon, zero-shot : ma t3allem 7atta chay 3la BTC).
- Validation glissante + MAE + **Diebold–Mariano**.
- **Résultats** (juin–sept. 2021, MAE en $) : SARIMA 999, **naïf 1 000**, ARIMAX-VADER 1 003, ARIMA 1 004, LSTM 1 019, **Chronos 1 131**.
- **Diebold–Mariano** : ARIMA, SARIMA, ARIMAX, LSTM → p > 0,3 : **7atta wa7ed ma ghleb el naïf** → BTC ~ marche aléatoire 3la 48 h (résultat normal, mech ghalta). **Chronos : p = 0,017 → significativement ASWA9 mel naïf** (+13 %) : modèle de fondation zero-shot ma yfhemch el dynamique mta3 BTC en 2021 ; "kbir" ma ya3nich "a7sen".
- Corrélation sentiment / rendement futur = 0,04 (ta9riban 0) : el sentiment mta3 canaux de pump ywassef nachat el canal, mech el marché.

## 10 — Démo rejouée (validation semaine 7) ✅ données réelles
- Événement mel test : sa3a b'sa3a mel τ − 72 h → τ − 1 h : CUSUM w alarmes 🔴 ; à τ − 1 h : top 10 mta3 el classement ; à τ : révélation.
- Règle **fixée à l'avance** (`EVENT_INDEX = 0`) : **awel pump mel test** (ordre chronologique) elli 3andou data kafya — ma testa3melch ni alarme ni rang. Seuils CUSUM gelés (notebook 06), classement b'RF (meilleur 3al validation).
- Exemple actuel : événement 755, canal C086, Binance, 11/05/2021 16:09 UTC → **ma famma 7atta alarme CUSUM** 9bal τ − 1 h, ama el cible **QLC** classée **1ʳᵉ/260** à τ − 1 h. Fel test kamel : top 10 = 58 %, alarme CUSUM = 24 %.
- El message lel jury : **CUSUM y9ollek "famma 7aja"**, **el classement y9ollek "anéhi crypto"** → ki ytla9aw (alarme + top 10) el alerte tkoun a9wa w fausses alarmes a9al.

## Tests automatiques (`tests/`) ✅
- `python -m pytest -q tests` (wala double-clic 3la `lancer_tests_et_demo.bat`) : **50 tests**, kol wa7ed y'gardi 9a3da mel protocole.
- **Test de fuite temporelle** : na7sbou les variables, ba3d **nbaddlou b'9wa kol chay ba3d τ − 1 h** (prix ×50, volume ×1000). Ken variable wa7da tetbaddel → el code ychouf el mosta9bel → test yfechel. W test 3aks : el bougie elli tsakker **bidhabt** à τ − 1 h lazem tetsta3mel.
- Les autres : découpage chronologique 3al dates exactes, HR@k 3la exemple b'yeddina, ex-æquo départagés au hasard (sinon modèle "score constant" ya3ti HR@1 = 1), CUSUM, Diebold–Mariano, w refus de tout pickle mech numpy (sécurité).
- **Bug l9inah b'les tests** : fonction utilitaire `price_features_one` (mech mesta3mla fel pipeline) kénet t9ass el temps ghalet m3a pandas 3 (microsecondes vs nanosecondes). El pipeline el 7a9i9i (`add_price_features`) kén s7i7 → **les résultats ma tbaddlouch**. Tsala7 w zedna test bech ma yarja3ch. 9oulha lel jury : hedha bidhabt 3lech na3mlou tests.

---

## Questions probables du jury

**3lech découpage chronologique ?** Bech nprédiw el futur bel passé. Split aléatoire = fuite → résultats optimistes.
**Chnowa fuite temporelle ?** Info mech disponible au moment de la décision. Kol variable < τ − 1 h, standardisation 3al train, test mara wa7da.
**3lech HR@k mech accuracy ?** 0,5 % positifs → "jamais" ya3ti 99,5 % accuracy.
**3lech GARCH 9bal CUSUM ?** Volatilité tetbaddel ; GARCH ynormalisi bech période agitée normale ma ta3tich fausse alarme.
**Kifech khtartou h ?** Simulation de l'ARL₀ sous H0 (Student), cible 720 h.
**3lech Wilcoxon zeda ?** Queues épaisses → moyenne tetjar b'quelques pumps extrêmes ; Wilcoxon bel rangs, robuste.
**3lech TF-IDF fel réseau ?** Trait mouchtarek bin canaux lkol ma y9oul chay (idf = 0) ; trait rare = suspect.
**3lech modèle nul ?** Bech nthabtou elli la synchronisation mech hasard : nkhaltou les dates, ken les liens yemchiw → coordination réelle.
**SHAP chnowa ?** Valeurs de Shapley : contribution moyenne de chaque variable sur toutes les coalitions ; somme = prédiction.
**SNN vs LSTM ?** Attention trabet direct kol candidat b'kol pump passé ; LSTM yfout pas à pas w ynsa.
**Coût des faux positifs ?** Crypto innocente soupçonnée, investisseurs ybi3ou bla sbab, confiance tetna9es → seuil calibré.

## Chnowa mazel (selon les rôles)
- Rapport ≤ 25 pages (structure : intro, état de l'art = notebook 00, données = 01, méthodes = formules des notebooks, résultats, discussion/limites).
- Dépôt Git : `git init`, commits **signés** par chaque membre, tag `v1.0` à la fin de la semaine 6.
- Reproduction du SNN **TensorFlow 1** (E6) : kol chay wjed fi `reproduction_tf1/` (environnement Python 3.7, script `run_tf1.py`, README). `python run_all.py` ylanceh wa7dou (étape `tf1`, env conda `snn_tf1` ; 3 modèles × 5 graines, ~10 h la première fois, ba3d yaqra el cache). **5 graines** kima el reste, époque 30 ; ken t9os, 3awed nafs el commande w ykammel men win wa9ef. Ba3dha `extract_coin_mapping.py` → el notebook 08 yzid wa7dou el variante **SNN_S** b'`wv_embedding.pkl`.
- Tlanci kol chay 3al 100 % des données (`python data/download_data.py --full` ba3d `python run_all.py --no-download`, wala double-clic 3la `lancer_tout.bat`) w t'vérifi les phrases 🧭.
