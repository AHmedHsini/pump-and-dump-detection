"""Reproduction du SNN original de [A1] (sujet II.C.2) — à lancer dans l'environnement snn_tf1.

    conda activate snn_tf1
    python reproduction_tf1/run_tf1.py                 # tout : téléchargement + SNN_S + SNN + DNN
    python reproduction_tf1/run_tf1.py --models snn_s  # un seul modèle

Étapes :
 1. clone du dépôt de [A1] dans reproduction_tf1/A1_repo (si absent) ;
 2. téléchargement de train_sample / test_sample (Google Drive de [A1]) avec gdown ;
 3. entraînement (run_train.py) puis évaluation (run_eval.py) pour chaque modèle :
      snn_s : code ORIGINAL (embedding de mots wv_embedding.pkl, figé)   -> SNN_S de [A1]
      snn   : même code, embedding de crypto APPRIS (ligne « cold start » de data_loader.py)
      dnn   : modèle DNN de [A1]
 4. lecture des HR@k dans les journaux -> results/partie2_modelisation/tables/08b_snn_tf1.csv

⚠️ run_eval.py de [A1] évalue les époques 15 à 30 SUR LE TEST. Choisir la meilleure époque sur le test
serait une fuite (le protocole du sujet l'interdit) : on rapporte donc l'époque 30 (dernière, choix fixé
à l'avance) et, à titre de comparaison seulement, le maximum sur les époques (« comme [A1] »).
"""
import argparse
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE / "A1_repo"
SEQ = REPO / "TargetCoinPrediction" / "SeqModel"
FEAT = REPO / "TargetCoinPrediction" / "FeatGeneration" / "feature"
DRIVE = {"train": "1u2Ichky12k-ZTHDhqgFLM5WzlH26JnKa", "test": "1slLs-OqMqzLHrmvzbf8xlyP2zzDpIk1R"}
OUT = ROOT / "results" / "partie2_modelisation" / "tables"
LEARNED_LINE = 'coin_lookup_table = tf.get_variable("coin_embedding_var", [self.feat_config["n_coin"], self.feat_config["d_coin"]])'
WV_LINE = 'coin_lookup_table = tf.constant(wv_embedding, name="coin_embedding_var", dtype=tf.float32)'


def sh(cmd, cwd=None, log=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        Path(log).write_text(p.stdout, encoding="utf-8")
    print(p.stdout[-2000:])
    if p.returncode:
        raise SystemExit(f"échec ({p.returncode}) : {' '.join(map(str, cmd))}")
    return p.stdout


def prepare():
    if not REPO.exists():
        try:
            sh(["git", "clone", "--depth", "1", "https://github.com/Bayi-Hu/Pump-and-Dump-Detection-on-Cryptocurrency", str(REPO)])
        except (SystemExit, FileNotFoundError):            # pas de git : archive zip de GitHub
            import io, urllib.request, zipfile
            url = "https://codeload.github.com/Bayi-Hu/Pump-and-Dump-Detection-on-Cryptocurrency/zip/refs/heads/master"
            print("git indisponible -> téléchargement de l'archive", url)
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=600).read()))
            tmp = HERE / "_zip"
            z.extractall(tmp)
            next(tmp.iterdir()).rename(REPO)
    FEAT.mkdir(parents=True, exist_ok=True)
    for split, fid in DRIVE.items():
        target = FEAT / f"{split}_sample.csv"
        if target.exists():
            continue
        archive = HERE / f"{split}.tar.gz"
        if not archive.exists():
            import gdown
            gdown.download(id=fid, output=str(archive), quiet=False)
        try:
            with tarfile.open(archive) as t:
                t.extractall(HERE / f"_{split}")
            found = next((HERE / f"_{split}").rglob("*.csv"))
        except tarfile.ReadError:                       # le fichier Drive est peut-être déjà un CSV
            found = archive
        shutil.move(str(found), str(target)) if found != archive else shutil.copy(found, target)
        print(f"{split}_sample.csv prêt ({target.stat().st_size / 1e6:.0f} Mo)")


def patch_windows():
    """run_train.py de [A1] crée un DataFrame avec dtype=int : int32 sous Windows -> OverflowError sur les
    horodatages lors de l'évaluation. int64 = comportement Linux de [A1] (scores inchangés)."""
    f = SEQ / "run_train.py"
    s = f.read_text(encoding="utf-8")
    old = '              "y_pred_proba": pre_probas},\n        dtype=int\n'
    if old in s:
        f.write_text(s.replace(old, '              "y_pred_proba": pre_probas},\n        dtype="int64"\n'), encoding="utf-8")
        print("run_train.py : dtype=int -> int64 (correctif Windows)")


def set_embedding(mode):
    f = SEQ / "data_loader.py"
    s = f.read_text(encoding="utf-8")
    wv = "            " + WV_LINE
    learned = "            " + LEARNED_LINE
    s = s.replace("            # " + LEARNED_LINE, learned) if mode == "learned" else s
    if mode == "learned":
        s = s.replace(wv, "            # " + WV_LINE)
    else:
        s = s.replace("            # " + WV_LINE, wv).replace(learned, "            # " + LEARNED_LINE)
    f.write_text(s, encoding="utf-8")


def parse(log_text):
    rows, cur = [], {}
    for line in log_text.splitlines():
        m = re.match(r"epoch=(\d+), auc=([\d.]+)", line)
        if m:
            cur = {"epoch": int(m.group(1)), "AUC": float(m.group(2))}
            rows.append(cur)
        m = re.match(r"HitRate@(\d+)=([\d.]+)", line)
        if m and cur:
            cur[f"HR@{m.group(1)}"] = float(m.group(2))
    return rows


def run(model_name):
    arch = "dnn" if model_name == "dnn" else "snn"
    set_embedding("wv" if model_name == "snn_s" else "learned")
    ck = f"ckpt_{model_name}"
    common = [f"--model={arch}", "--max_seq_length=8", f"--checkpointDir={ck}"]
    sh([sys.executable, "run_train.py", *common, "--epoch=30", "--batch_size=256", "--learning_rate=1e-4",
        "--dropout_rate=0.2", "--do_train=True"], cwd=SEQ, log=HERE / f"log_train_{model_name}.txt")
    out = sh([sys.executable, "run_eval.py", *common], cwd=SEQ, log=HERE / f"log_eval_{model_name}.txt")
    return parse(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["snn_s", "snn", "dnn"])
    args = ap.parse_args()
    prepare()
    patch_windows()
    import pandas as pd
    table = []
    for m in args.models:
        rows = pd.DataFrame(run(m))
        if rows.empty:
            print(f"aucun résultat lu pour {m} (voir log_eval_{m}.txt)")
            continue
        last = rows.sort_values("epoch").iloc[-1]
        best = rows.loc[rows["HR@10"].idxmax()]
        table.append({"modèle": f"{m.upper()} TF1 (époque {int(last.epoch)}, protocole)", **{k: last[k] for k in rows.columns if k.startswith("HR@") or k == "AUC"}})
        table.append({"modèle": f"{m.upper()} TF1 (meilleure époque {int(best.epoch)} sur le test, comme [A1])", **{k: best[k] for k in rows.columns if k.startswith("HR@") or k == "AUC"}})
    set_embedding("wv")                                  # on remet le code original
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).round(3).to_csv(OUT / "08b_snn_tf1.csv", index=False)
    print(pd.DataFrame(table).round(3).to_string(index=False))
    print("-> results/partie2_modelisation/tables/08b_snn_tf1.csv")
