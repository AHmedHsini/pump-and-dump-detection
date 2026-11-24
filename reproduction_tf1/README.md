# Reproduction du SNN original de [A1] (sujet II.C.2 et II.C.3) — rôle E6

Le dépôt de [A1] est écrit en **TensorFlow 1** (Python 3.7). On l'exécute dans un environnement **séparé**
(`snn_tf1`), pour ne pas casser le `.venv` du projet (Python 3.11 + PyTorch).

## 1. Créer l'environnement (une seule fois)
```bash
conda env create -f reproduction_tf1/environment_tf1.yml
conda activate snn_tf1
```

## 2. Lancer la reproduction
```bash
python reproduction_tf1/run_tf1.py              # SNN_S, SNN et DNN (long sur CPU : plusieurs heures)
python reproduction_tf1/run_tf1.py --models snn_s
```
Le script clone le dépôt, télécharge `train_sample` / `test_sample` (Google Drive de [A1], ≈ 132 000 lignes),
entraîne puis évalue chaque modèle et écrit `results/partie2_modelisation/tables/08b_snn_tf1.csv`.

| variante | ce qui change dans `data_loader.py` de [A1] |
|---|---|
| `snn_s` | code original : `coin_lookup_table = tf.constant(wv_embedding)` → embedding de mots **figé** (SNN_S) |
| `snn` | ligne « cold start » activée : `tf.get_variable(...)` → embedding de crypto **appris** (SNN) |
| `dnn` | `--model=dnn` |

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
- `gdown` refuse le téléchargement (quota Google Drive) : télécharger les deux fichiers à la main depuis les liens
  du README de [A1] et les placer dans `reproduction_tf1/` sous les noms `train.tar.gz` et `test.tar.gz`.
- Très lent sur CPU : réduire `--epoch` dans `run_tf1.py` pour un premier essai (et le dire dans le rapport).
