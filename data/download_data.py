"""Télécharge toutes les données nécessaires (à lancer UNE fois, avec internet).

    python data/download_data.py            # dépôt [A1] + BTC + cryptos ciblées (rapide, ~10 min)
    python data/download_data.py --full     # + tous les candidats (variables de prix pour le ML, long)

Les données ne sont pas redistribuées avec le projet (le dépôt de [A1] n'a pas de licence) :
chaque membre de l'équipe les télécharge avec ce script.

Code de sortie : 0 si tout est disponible ; 1 si un fichier du dépôt [A1] ou un fichier Binance n'a pas pu être
téléchargé pour une raison RÉSEAU (les 404 « crypto non listée ce mois-là » sont normaux). Relancer suffit :
les fichiers déjà présents ne sont pas retéléchargés.
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src import binance  # noqa: E402
from src.binance import download_many, months_between  # noqa: E402

FILES = {
    "Data/Telegram/Labeled/PD_logs_cleaned.txt": "PD_logs_cleaned.txt",
    "TargetCoinPrediction/FeatGeneration/raw/coinDate2Statistics_pred3d.json": "coinDate2Statistics_pred3d.json",
    "TargetCoinPrediction/FeatGeneration/raw/neg_coin_gecko_statistics.txt": "neg_coin_gecko_statistics.txt",
    "TargetCoinPrediction/FeatGeneration/raw/neg_binance_required_file_name.txt": "neg_binance_required_file_name.txt",
    "TargetCoinPrediction/FeatGeneration/raw/binanceSymbol2CoinId.json": "binanceSymbol2CoinId.json",
    "TargetCoinPrediction/FeatGeneration/feature/wv_embedding.pkl": "wv_embedding.pkl",
    "Data/Telegram/Labeled/pred_pump_message.csv": "pred_pump_message.csv",   # messages (bonus VADER)
}


def download_repo_files():
    """Récupère uniquement les petits fichiers utiles du dépôt GitHub (pas les 1,3 Go)."""
    missing = [dst for dst in FILES.values() if not (config.DATA_RAW / dst).exists()]
    if not missing:
        print("[repo] fichiers déjà présents")
        return
    base = "https://raw.githubusercontent.com/Bayi-Hu/Pump-and-Dump-Detection-on-Cryptocurrency/master/"
    for src, dst in FILES.items():
        out = config.DATA_RAW / dst
        if out.exists():
            continue
        print(f"[repo] {src}")
        try:
            with urllib.request.urlopen(base + src, timeout=60) as r:
                data = r.read()
        except Exception as e:
            sys.exit(f"ERREUR : téléchargement impossible de {base + src} ({e}). Vérifier la connexion puis relancer.")
        out.write_bytes(data)


def binance_jobs(full: bool):
    ev = pd.read_csv(config.DATA_RAW / "PD_logs_cleaned.txt", sep="\t")
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], utc=True)
    ev = ev[(ev.exchange == "binance") & (ev.pair == "BTC")]
    jobs = set()
    # 1) BTC/USDT horaire = « marché » (étude d'événement, prévision ARIMA/SARIMA/LSTM/Chronos)
    for y, m in months_between(pd.Timestamp("2019-01-01"), pd.Timestamp("2022-01-31")):
        jobs.add(("BTCUSDT", "1h", y, m))
    # 2) chaque crypto ciblée : mois du pump + 2 mois avant (période calme pour GARCH)
    for r in ev.itertuples():
        for y, m in months_between(r.timestamp - pd.Timedelta(days=62), r.timestamp):
            jobs.add((r.coin.upper() + "BTC", "1h", y, m))
    # 3) chandeliers à la MINUTE pour l'anatomie de 20 pumps (I.3) et la démo (mois du pump)
    sample = ev.assign(h=ev.timestamp.dt.floor("h")).drop_duplicates(["coin", "h"])
    sample = sample[sample.timestamp >= "2019-06-01"].sample(min(40, len(sample)), random_state=0)
    for r in sample.itertuples():
        jobs.add((r.coin.upper() + "BTC", "1m", r.timestamp.year, r.timestamp.month))
    # 4) option --full : tous les candidats (pour les variables de prix du classement)
    if full:
        sys.path.insert(0, str(ROOT))
        from src.data_loading import build_candidates, load_events
        cand = build_candidates(load_events())
        for (coin, t), _ in cand.groupby(["coin", cand.timestamp.dt.to_period("M")]):
            for p in (t - 1, t):
                jobs.add((coin + "BTC", "1h", p.year, p.month))
    return sorted(jobs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="télécharge aussi tous les candidats (long)")
    args = ap.parse_args()
    os.environ.pop("PUMP_STRICT", None)   # ici on compte les échecs réseau nous-mêmes (sortie 1 à la fin)
    download_repo_files()
    jobs = binance_jobs(args.full)
    print(f"[binance] {len(jobs)} fichiers mensuels à vérifier/télécharger…")
    n = download_many(jobs)
    print(f"[binance] {n}/{len(jobs)} disponibles (les autres n'existent pas chez Binance : crypto non listée ce mois-là)")
    if binance.NETWORK_FAILURES or n == 0:
        for f in binance.NETWORK_FAILURES[:10]:
            print("   échec :", *f[:4], "-", f[4][:120])
        sys.exit(f"ERREUR : {len(binance.NETWORK_FAILURES)} fichier(s) Binance non téléchargé(s) pour une raison réseau "
                 "(https://data.binance.vision). Relancer la commande : seuls les fichiers manquants seront repris.")
    print("[données] OK" + (" (mode --full : tous les candidats)" if args.full else ""))
