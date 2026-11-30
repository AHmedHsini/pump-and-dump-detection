"""Reproduction des modèles originaux de [A1] (sujet II.C.2) — à lancer dans l'environnement snn_tf1.

    conda activate snn_tf1
    python reproduction_tf1/run_tf1.py                        # tout : SNN_S, SNN, DNN x graines 0 à 4
    python reproduction_tf1/run_tf1.py --models snn_s         # un seul modèle
    python reproduction_tf1/run_tf1.py --seeds 0 1 --jobs 2   # certaines graines, 2 exécutions en parallèle

Étapes :
 1. clone du dépôt de [A1] dans reproduction_tf1/A1_repo (si absent) ;
 2. téléchargement de train_sample / test_sample (Google Drive de [A1]) avec gdown ;
 3. pour chaque modèle et chaque graine : entraînement (run_train.py, 30 époques) puis évaluation (run_eval.py) :
      snn_s : code ORIGINAL (embedding de mots wv_embedding.pkl, figé)   -> SNN_S de [A1]
      snn   : même code, embedding de crypto APPRIS (ligne « cold start » de data_loader.py)
      dnn   : modèle DNN de [A1]
 4. tableaux -> results/partie2_modelisation/tables/
      08b_snn_tf1_par_graine.csv : chaque modèle, graine et époque évaluée (15 à 30)
      08b_snn_tf1.csv            : moyenne ± écart-type (échantillon, ddof = 1) sur les graines

Graines : run_train.py de [A1] ne fixe aucune graine ; on y ajoute tf.set_random_seed(A1_SEED) (+ numpy, random).
5 graines (0 à 4), comme les autres modèles du projet. Coût sur CPU : ≈ 2 h par SNN / SNN_S, ≈ 15 min par DNN,
≈ 20 min d'évaluation par exécution ; --jobs lance plusieurs exécutions en parallèle.

Chaque (modèle, graine) a son propre dossier de travail A1_repo/TargetCoinPrediction/SeqModel_<modèle>_s<graine>/
(copie du code de [A1] avec la bonne ligne d'embedding), ses checkpoints (ckpt_<modèle>/) et ses journaux
(reproduction_tf1/logs/). Reprise sûre après interruption :
  - ckpt_<modèle>/ENTRAINEMENT_OK n'est écrit qu'à la fin d'un entraînement complet ; sans lui (ou si la
    configuration ou la graine diffèrent), les checkpoints partiels sont effacés et l'entraînement recommence ;
  - ckpt_<modèle>/EVALUATION.json n'est écrit qu'après une évaluation complète ; sans lui, on ré-évalue.
--retrain force le ré-entraînement, --reeval la ré-évaluation.

⚠️ run_eval.py de [A1] évalue les époques 15 à 30 SUR LE TEST. Choisir la meilleure époque sur le test
serait une fuite (le protocole du sujet l'interdit) : le résultat principal est l'époque 30 (dernière, choix
fixé à l'avance) ; le maximum sur les époques (« comme [A1] ») n'est donné que pour expliquer l'écart avec [A1].
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE / "A1_repo"
SEQ = REPO / "TargetCoinPrediction" / "SeqModel"
FEAT = REPO / "TargetCoinPrediction" / "FeatGeneration" / "feature"
LOGS = HERE / "logs"
MODELS = ["snn_s", "snn", "dnn"]                     # ordre : les plus longs d'abord
SEEDS = [0, 1, 2, 3, 4]
EPOCH_PROTOCOLE = 30
TRAIN_ARGS = ["--epoch=30", "--batch_size=256", "--learning_rate=1e-4", "--dropout_rate=0.2", "--do_train=True"]
METRICS = ["AUC", "HR@1", "HR@3", "HR@5", "HR@10", "HR@20", "HR@30"]
DRIVE = {"train": "1u2Ichky12k-ZTHDhqgFLM5WzlH26JnKa", "test": "1slLs-OqMqzLHrmvzbf8xlyP2zzDpIk1R"}
OUT = ROOT / "results" / "partie2_modelisation" / "tables"
LEARNED_LINE = 'coin_lookup_table = tf.get_variable("coin_embedding_var", [self.feat_config["n_coin"], self.feat_config["d_coin"]])'
WV_LINE = 'coin_lookup_table = tf.constant(wv_embedding, name="coin_embedding_var", dtype=tf.float32)'


class RunError(RuntimeError):
    pass


def sh(cmd, cwd=None, log=None, env=None):
    """Lance une commande ; avec log, la sortie va directement dans le fichier (visible pendant l'exécution)."""
    print("$", " ".join(map(str, cmd)), f"(journal : {log})" if log else "", flush=True)
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            p = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
        out = Path(log).read_text(encoding="utf-8", errors="replace")
    else:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        out = p.stdout
        print(out[-2000:])
    if p.returncode:
        raise RunError(f"échec ({p.returncode}) : {' '.join(map(str, cmd))}" + (f" — voir {log}" if log else ""))
    return out


def prepare():
    if not REPO.exists():
        try:
            sh(["git", "clone", "--depth", "1", "https://github.com/Bayi-Hu/Pump-and-Dump-Detection-on-Cryptocurrency", str(REPO)])
        except (RunError, FileNotFoundError):            # pas de git : archive zip de GitHub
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
            try:
                import gdown
                gdown.download(id=fid, output=str(archive), quiet=False)
            except Exception as e:
                if archive.exists():
                    archive.unlink()
                raise SystemExit(f"ERREUR : téléchargement Google Drive de {split}_sample impossible ({type(e).__name__}: {e}). "
                                 f"Télécharger le fichier à la main (voir reproduction_tf1/README.md) et le placer sous {archive}.")
            if not archive.exists() or archive.stat().st_size == 0:
                raise SystemExit(f"ERREUR : {archive} vide ou absent après gdown (quota Google Drive ?). "
                                 "Voir reproduction_tf1/README.md, section « Problèmes fréquents ».")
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


def patch_seed():
    """Ajoute une graine fixe à run_train.py de [A1] (graine du graphe TF, numpy, random), lue dans A1_SEED."""
    f = SEQ / "run_train.py"
    s = f.read_text(encoding="utf-8")
    marker = "tf.disable_v2_behavior()\n"
    seed_line = ("import os as _os, random as _random, numpy as _np  # graine ajoutée (reproduction_tf1/run_tf1.py)\n"
                 "_SEED = int(_os.environ.get('A1_SEED', '0')); tf.set_random_seed(_SEED); _np.random.seed(_SEED); _random.seed(_SEED)\n")
    if seed_line not in s:
        if marker not in s:
            raise SystemExit("ERREUR : run_train.py de [A1] a changé (ligne tf.disable_v2_behavior() introuvable)")
        f.write_text(s.replace(marker, marker + seed_line, 1), encoding="utf-8")
        print("run_train.py : graine fixe ajoutée (variable A1_SEED)")


def set_embedding(mode, folder=SEQ):
    f = folder / "data_loader.py"
    s = f.read_text(encoding="utf-8")
    wv = "            " + WV_LINE
    learned = "            " + LEARNED_LINE
    if mode == "learned":
        s = s.replace("            # " + LEARNED_LINE, learned).replace(wv, "            # " + WV_LINE)
    else:
        s = s.replace("            # " + WV_LINE, wv).replace(learned, "            # " + LEARNED_LINE)
    f.write_text(s, encoding="utf-8")
    active = learned if mode == "learned" else wv
    if not any(line.rstrip() == active for line in s.splitlines()):
        raise RunError(f"impossible de régler l'embedding « {mode} » dans {f}")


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


def workdir(model_name, seed):
    """Copie du code de [A1] propre à ce (modèle, graine) : les exécutions parallèles ne se gênent pas."""
    wd = SEQ.parent / f"SeqModel_{model_name}_s{seed}"
    wd.mkdir(exist_ok=True)
    for item in SEQ.iterdir():
        if item.name.startswith("ckpt_") or item.name == "__pycache__":
            continue
        dst = wd / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    set_embedding("wv" if model_name == "snn_s" else "learned", wd)
    return wd


def config(model_name, seed):
    arch = "dnn" if model_name == "dnn" else "snn"
    common = [f"--model={arch}", "--max_seq_length=8", f"--checkpointDir=ckpt_{model_name}"]
    return common, {"args": common + TRAIN_ARGS, "seed": seed}


def read_json(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run(model_name, seed, retrain=False, reeval=False):
    """Entraîne (si besoin) puis évalue un (modèle, graine) ; renvoie les lignes époque par époque."""
    tag = f"{model_name} graine {seed}"
    common, cfg = config(model_name, seed)
    wd = workdir(model_name, seed)
    ck = wd / f"ckpt_{model_name}"
    legacy = SEQ / f"ckpt_{model_name}"                # ancien emplacement (une seule graine, avant le passage à 5)
    if not ck.exists() and read_json(legacy / "ENTRAINEMENT_OK") == cfg:
        shutil.move(str(legacy), str(ck))
        print(f"{tag} : checkpoints déjà entraînés déplacés depuis {legacy}", flush=True)
    stamp, evaluation = ck / "ENTRAINEMENT_OK", ck / "EVALUATION.json"
    env = dict(os.environ, A1_SEED=str(seed), PYTHONUTF8="1")
    if not retrain and read_json(stamp) == cfg:
        print(f"{tag} : déjà entraîné avec la même configuration -> pas de ré-entraînement", flush=True)
    else:
        if ck.exists():
            shutil.rmtree(ck)                          # checkpoints partiels ou d'une autre configuration
        sh([sys.executable, "run_train.py", *common, *TRAIN_ARGS], cwd=wd, env=env,
           log=LOGS / f"train_{model_name}_s{seed}.txt")
        stamp.write_text(json.dumps(cfg), encoding="utf-8")
        if evaluation.exists():
            evaluation.unlink()
        print(f"{tag} : entraînement terminé", flush=True)
    cached = read_json(evaluation)
    if not (retrain or reeval) and cached and cached.get("cfg") == cfg and cached.get("rows"):
        print(f"{tag} : évaluation déjà faite -> réutilisée", flush=True)
        return cached["rows"]
    out = sh([sys.executable, "run_eval.py", *common], cwd=wd, env=env, log=LOGS / f"eval_{model_name}_s{seed}.txt")
    rows = parse(out)
    if not any(r.get("epoch") == EPOCH_PROTOCOLE and "HR@10" in r for r in rows):
        raise RunError(f"{tag} : époque {EPOCH_PROTOCOLE} absente des résultats (voir {LOGS / f'eval_{model_name}_s{seed}.txt'})")
    evaluation.write_text(json.dumps({"cfg": cfg, "rows": rows}), encoding="utf-8")
    print(f"{tag} : évaluation terminée (HR@10 époque {EPOCH_PROTOCOLE} = "
          f"{next(r['HR@10'] for r in rows if r['epoch'] == EPOCH_PROTOCOLE):.3f})", flush=True)
    return rows


def summarize(per_seed):
    """per_seed : DataFrame (modèle, graine, epoch, métriques). Renvoie le tableau moyenne ± écart-type
    (écart-type d'échantillon, ddof = 1) : époque 30 (protocole) et meilleure époque sur le test par graine (comme [A1])."""
    import pandas as pd

    def fmt(x):
        x = pd.Series(x, dtype=float)
        return f"{x.mean():.3f}" if len(x) < 2 else f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"

    table = []
    for m in [m for m in MODELS if m in set(per_seed["modèle"])]:
        d = per_seed[per_seed["modèle"] == m]
        last = d[d["epoch"] == EPOCH_PROTOCOLE].sort_values("graine")
        best = d.loc[d.groupby("graine")["HR@10"].idxmax()].sort_values("graine")
        n = last["graine"].nunique()
        table.append({"modèle": f"{m.upper()} TF1 (époque {EPOCH_PROTOCOLE}, protocole)",
                      **{k: fmt(last[k]) for k in METRICS}, "graines": n})
        table.append({"modèle": f"{m.upper()} TF1 (meilleure époque sur le test par graine, comme [A1])",
                      **{k: fmt(best[k]) for k in METRICS}, "graines": n,
                      "époques": " ".join(str(int(e)) for e in best["epoch"])})
    return pd.DataFrame(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS, choices=MODELS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("TF1_JOBS", "3")),
                    help="exécutions (modèle, graine) en parallèle (défaut 3, ou variable TF1_JOBS)")
    ap.add_argument("--prepare-only", action="store_true", help="seulement clone + téléchargement (pour coin2id_a1.csv)")
    ap.add_argument("--retrain", action="store_true", help="ré-entraîner même si un entraînement identique existe")
    ap.add_argument("--reeval", action="store_true", help="ré-évaluer même si une évaluation identique existe")
    args = ap.parse_args()
    prepare()
    if args.prepare_only:
        sys.exit(0)
    patch_windows()
    patch_seed()
    set_embedding("wv")                                 # le dossier standard garde le code original de [A1]
    import pandas as pd

    tasks = [(m, s) for m in args.models for s in args.seeds]
    print(f"{len(tasks)} exécutions (modèle, graine), {args.jobs} en parallèle", flush=True)

    def job(t):
        try:
            return t, run(*t, retrain=args.retrain, reeval=args.reeval), None
        except Exception as e:                          # une exécution en échec n'arrête pas les autres
            print(f"✗ {t[0]} graine {t[1]} : {e}", flush=True)
            return t, None, e

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        results = list(ex.map(job, tasks))
    failed = [(t, e) for t, _, e in results if e is not None]
    if failed:
        raise SystemExit("ERREUR : exécutions TF1 en échec (relancer la même commande reprend là où c'était) :\n"
                         + "\n".join(f"  - {m} graine {s} : {e}" for (m, s), e in failed))
    per_seed = pd.DataFrame([{"modèle": m, "graine": s, **r} for (m, s), rows, _ in results for r in rows])
    per_seed = per_seed[["modèle", "graine", "epoch", *METRICS]].sort_values(["modèle", "graine", "epoch"])
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed.round(4).to_csv(OUT / "08b_snn_tf1_par_graine.csv", index=False)
    table = summarize(per_seed)
    table.to_csv(OUT / "08b_snn_tf1.csv", index=False)
    print(table.to_string(index=False))
    print("-> results/partie2_modelisation/tables/08b_snn_tf1.csv et 08b_snn_tf1_par_graine.csv")
