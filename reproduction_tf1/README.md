# Reproduction du SNN original de [A1] (sujet II.C.2 et II.C.3) — rôle E6

Le dépôt de [A1] est écrit en **TensorFlow 1** (Python 3.7). On l'exécute dans un environnement **séparé**
(`snn_tf1`), pour ne pas casser le `.venv` du projet (Python 3.12 + PyTorch).

## 1. Créer l'environnement (une seule fois)
```bash
conda env create -f reproduction_tf1/environment_tf1.yml
conda activate snn_tf1
```

## 2. Lancer la reproduction
Elle fait partie de la chaîne complète (`make all` = `python run_all.py`, étapes `tf1` puis `mapping`), qui trouve ou crée
l'environnement `snn_tf1` toute seule. Pour la lancer seule, depuis le `.venv` du projet :
```bash
python run_all.py --steps tf1 mapping
```
ou directement dans l'environnement TF1 :
```bash
python reproduction_tf1/run_tf1.py                          # SNN_S, SNN, DNN × graines 0 à 4 (≈ 10 h sur CPU)
python reproduction_tf1/run_tf1.py --models snn_s --seeds 0 1  # sous-ensemble
python reproduction_tf1/run_tf1.py --jobs 2                    # exécutions en parallèle (défaut : TF1_JOBS ou 3)
python reproduction_tf1/run_tf1.py --reeval                    # ré-évaluer sans ré-entraîner ; --retrain : tout refaire
```
Le script clone le dépôt, télécharge `train_sample` / `test_sample` (Google Drive de [A1], ≈ 132 000 lignes),
entraîne puis évalue chaque (modèle, graine) et écrit dans `results/partie2_modelisation/tables/` :
- `08b_snn_tf1_par_graine.csv` : toutes les époques évaluées (15 à 30), pour chaque modèle et chaque graine ;
- `08b_snn_tf1.csv` : moyenne ± écart-type (échantillon, 5 graines) à l'**époque 30**, et la meilleure époque sur le
  test de chaque graine « comme [A1] » (comparaison seulement).

Chaque (modèle, graine) a son propre dossier `A1_repo/TargetCoinPrediction/SeqModel_<modèle>_s<graine>/` (checkpoints
`ckpt_<modèle>/`, marqueur `ENTRAINEMENT_OK`, cache `EVALUATION.json`) et ses journaux `logs/train_<modèle>_s<graine>.txt`
et `logs/eval_<modèle>_s<graine>.txt`. **Reprise** : après une interruption, relancer la même commande ; ce qui est
déjà entraîné (même configuration) ou évalué est réutilisé, le reste est refait. Une exécution en échec n'arrête pas
les autres ; le script les liste à la fin et sort avec un code non nul.

| variante | ce qui change dans `data_loader.py` de [A1] |
|---|---|
| `snn_s` | code original : `coin_lookup_table = tf.constant(wv_embedding)` → embedding de mots **figé** (SNN_S) |
| `snn` | ligne « cold start » activée : `tf.get_variable(...)` → embedding de crypto **appris** (SNN) |
| `dnn` | `--model=dnn` |

**Graines.** `run_train.py` de [A1] ne fixe aucune graine : `run_tf1.py` y ajoute `tf.set_random_seed(A1_SEED)` (avec les
graines NumPy et Python) et lance les graines 0 à 4, comme le reste du projet. Coût mesuré sur CPU (16 cœurs), 3 exécutions
en parallèle : SNN_S et SNN ≈ 2–2,5 h d'entraînement par graine, DNN ≈ 15–20 min, ≈ 20 min d'évaluation par exécution ;
≈ 10 h au total pour les 15 exécutions.

**Résultats (époque 30, 5 graines, HR@10)** : SNN_S 0,585 ± 0,022 ; SNN 0,333 ± 0,040 ; DNN 0,498 ± 0,030
(publié par [A1] : SNN_S 0,623, SNN 0,596).

⚠️ **Protocole.** `run_eval.py` de [A1] évalue les époques 15 à 30 **sur le test**. Prendre la meilleure
époque sur le test est une **fuite** (interdit par le sujet). Le tableau donne donc l'**époque 30** (choisie
à l'avance) et, à côté, le maximum « comme [A1] », uniquement pour expliquer l'écart avec leurs chiffres.

## 3. SNN_S dans notre réimplémentation PyTorch (notebook 08)
`wv_embedding.pkl` est une matrice 378 × 8 ; il faut savoir **quelle ligne correspond à quelle crypto**.
Cette table n'est pas dans le dépôt, mais les fichiers `train_sample` / `test_sample` contiennent `coin` et `coin_id` :
```bash
# avec le Python du projet (.venv), après l'étape 2 (ou au moins le téléchargement)
python reproduction_tf1/extract_coin_mapping.py     # -> data/raw/coin2id_a1.csv
python run_all.py --no-download --only 08           # le notebook 08 ajoute alors la variante SNN_S
```
(Nous avons vérifié qu'on ne peut **pas** deviner cette table : les 377 cryptos sont triées par ordre alphabétique
dans le code de [A1], mais l'une des 378 cryptos des statistiques CoinGecko manque, et aucune des 378 hypothèses
ne se distingue des autres.)

## 4. Problèmes fréquents
- `conda` introuvable : installer Miniconda, ou utiliser un Python 3.7 + `pip install -r` des paquets du fichier yml.
- `gdown` refuse le téléchargement (quota Google Drive, réseau lent : 3,2 Go) : télécharger les deux fichiers à la main
  dans un navigateur et les placer dans `reproduction_tf1/` sous ces noms exacts (le script les décompresse lui-même) :
  - https://drive.google.com/file/d/1u2Ichky12k-ZTHDhqgFLM5WzlH26JnKa/view → `train.tar.gz` (2,2 Go)
  - https://drive.google.com/file/d/1slLs-OqMqzLHrmvzbf8xlyP2zzDpIk1R/view → `test.tar.gz` (1,0 Go)

  C'est ainsi qu'a été faite l'exécution vérifiée du 29/11/2026 (voir le README principal, « Pour le jury »).
- Pas de conda : `python reproduction_tf1/run_tf1.py --prepare-only` fonctionne avec le Python du projet (décompression
  seulement), ce qui suffit pour `extract_coin_mapping.py` et le notebook 08 ; le tableau TF1 versionné est alors réutilisé.
- Très lent sur CPU : réduire `--epoch` dans `run_tf1.py` pour un premier essai (et le dire dans le rapport).
