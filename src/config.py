"""Configuration centrale du projet (chemins, dates de découpage, graines).

Tout le projet lit ses paramètres ici : si on change une date ou une graine,
on la change à un seul endroit.
"""
from pathlib import Path

# ---------------------------------------------------------------- chemins
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"            # fichiers du dépôt GitHub de [A1]
DATA_BINANCE = ROOT / "data" / "binance"    # chandeliers Binance téléchargés
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

for _p in (DATA_RAW, DATA_BINANCE, DATA_PROCESSED, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

# organisation du sujet : Partie I (expertise du phénomène) et Partie II (modélisation)
PARTIES = {"partie1_expertise": "Partie I — Expertise du phénomène (semaines 1-2)",
           "partie2_modelisation": "Partie II — Modélisation (semaines 3-6)"}


def out_dirs(partie: str):
    """Dossiers de sortie d'une partie : results/<partie>/figures et results/<partie>/tables."""
    base = RESULTS / (partie if partie in PARTIES else "autres")
    fig, tab = base / "figures", base / "tables"
    fig.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    return fig, tab

GITHUB_REPO = "https://github.com/Bayi-Hu/Pump-and-Dump-Detection-on-Cryptocurrency"

# --------------------------------------------- protocole obligatoire (sujet)
# Découpage chronologique identique à [A1]
TRAIN_END = "2021-01-19"   # entraînement : t < TRAIN_END
VALID_END = "2021-05-10"   # validation   : TRAIN_END <= t < VALID_END ; test : t >= VALID_END

SEEDS = [0, 1, 2, 3, 4]    # au moins 5 graines, résultats = moyenne ± écart-type
HR_KS = [1, 3, 5, 10, 20, 30]
MAX_SEQ_LEN = 8            # longueur max de l'historique du canal (L <= 8)

# Résultats de référence de [A1] (à comparer, jamais à recopier)
REF_A1 = {
    "LR":   {"HR@1": 0.156, "HR@10": 0.449, "HR@30": 0.662},
    "RF":   {"HR@1": 0.189, "HR@10": 0.537, "HR@30": 0.731},
    "TCN":  {"HR@1": 0.256, "HR@10": 0.573, "HR@30": 0.770},
    "SNN":  {"HR@1": 0.260, "HR@10": 0.596, "HR@30": 0.797},
    "SNNS": {"HR@1": 0.277, "HR@10": 0.623, "HR@30": 0.823},
}


def set_seed(seed: int) -> None:
    """Fixe toutes les graines (numpy, random, torch) pour la reproductibilité."""
    import os
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
