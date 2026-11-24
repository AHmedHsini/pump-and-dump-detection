# Partie I — Expertise du phénomène (semaines 1 et 2)

Objectif : **comprendre** les pump-and-dump avant de les modéliser (objectifs O1, O2, O3 du sujet).

| notebook | sujet | question | responsable (sujet) |
|---|---|---|---|
| `00_synthese_bibliographique` | I.1 | pourquoi les capitalisations moyennes ? homogénéité ? cold start ? MAR / MiCA ? | E2 |
| `01_statistiques_descriptives` | I.2 | où, quand, qui, quoi ? test de Kolmogorov–Smirnov | E1 |
| `02_etude_evenement` | I.3 | rendement et volume **anormaux** avant le pump ? (CAR, Student, Wilcoxon, anatomie) | E3 |
| `03_homogeneite_intra_canal` | I.4 | les cibles d'un même canal se ressemblent-elles ? (cosinus, permutation) | E5 |
| `04_reseau_coordination` | I.5 | quels canaux agissent ensemble ? (TF-IDF, cosinus, Louvain, modèle nul) | E4 |

Résultats (à la racine du projet) : `results/partie1_expertise/figures` et `.../tables`.
Lancer seulement cette partie : `python run_all.py --no-download --partie 1`.

**Ce que la Partie I apporte à la Partie II** : la capitalisation et l'historique du canal deviennent des variables du classement (07) ;
l'homogénéité justifie le modèle séquentiel SNN (08) ; le pré-pump (02) justifie la détection CUSUM (06).
