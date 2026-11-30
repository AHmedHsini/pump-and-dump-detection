"""Régénère TOUS les tableaux et figures du rapport : c'est la commande unique du sujet (`make all` l'appelle).

    python run_all.py                       # chaîne complète (équivalent exact de `make all`)
    python run_all.py --no-download        # idem sans l'étape de téléchargement (données déjà présentes)
    python run_all.py --steps notebooks    # seulement certaines étapes
    python run_all.py --only 07 08         # seulement certains notebooks (raccourci de --steps notebooks)
    python run_all.py --partie 1           # seulement les notebooks de la Partie I

Étapes de la chaîne complète, dans l'ordre :
  1. data      data/download_data.py --full : dépôt [A1] + chandeliers Binance de TOUS les candidats (famille B)
  2. tf1       reproduction_tf1/run_tf1.py dans l'environnement conda SÉPARÉ `snn_tf1` (TensorFlow 1, Python 3.7)
               SNN_S, SNN, DNN x graines 0 à 4, époque 30 -> results/partie2_modelisation/tables/08b_snn_tf1.csv
               (moyenne ± écart-type) et 08b_snn_tf1_par_graine.csv ; ≈ 10 h sur CPU la première fois (3 exécutions en
               parallèle, variable TF1_JOBS), puis seulement relu : chaque (modèle, graine) garde ses checkpoints.
  3. mapping   reproduction_tf1/extract_coin_mapping.py -> data/raw/coin2id_a1.csv (requis par SNN_S, notebook 08)
  4. notebooks les 11 notebooks 00 … 10, exécutés en place -> results/partie1_expertise, results/partie2_modelisation
  5. figures   copie dans rapport_latex/figures/ des figures citées par rapport_latex/main.tex

Toute étape en échec arrête la chaîne avec un message clair et un code de sortie non nul.
Pendant la chaîne, PUMP_STRICT=1 : une donnée requise manquante (famille B, coin2id_a1.csv, tableau TF1,
téléchargement Binance en échec) est une ERREUR, pas un avertissement — les sorties versionnées ne peuvent donc
pas masquer une étape manquante.

Python de l'environnement TF1 : variable TF1_PYTHON si elle est définie, sinon l'environnement conda `snn_tf1`
(créé automatiquement depuis reproduction_tf1/environment_tf1.yml s'il n'existe pas et que conda est installé).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = sorted((p for p in ROOT.glob("notebooks/partie*/[0-9][0-9]_*.ipynb")), key=lambda p: p.name)
STEPS = ["data", "tf1", "mapping", "notebooks", "figures"]
TF1_ENV = "snn_tf1"


class StepError(Exception):
    pass


def project_kernel() -> str:
    """Noyau Jupyter qui utilise EXACTEMENT le Python qui lance ce script (celui du .venv).

    Sans cela, Jupyter peut prendre un autre Python installé sur la machine où statsmodels, torch…
    ne sont pas installés -> ModuleNotFoundError dans les notebooks.
    """
    kdir = ROOT / ".jupyter_kernels" / "kernels" / "pumpdump"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python (pump_dump .venv)", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter_kernels") + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    return "pumpdump"


def run(cmd, what, env=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env)
    if r.returncode:
        raise StepError(f"{what} : échec (code {r.returncode}). Voir les messages ci-dessus.")


# ---------------------------------------------------------------- étape 1
def step_data():
    run([sys.executable, "-u", ROOT / "data" / "download_data.py", "--full"], "téléchargement des données (--full)")
    # le jeu de classement en cache dépend des données : on le reconstruit à partir des données à jour
    cache = ROOT / "data" / "processed" / "ranking_dataset.parquet"
    if cache.exists():
        cache.unlink()
        print(f"cache supprimé (sera reconstruit par le notebook 07) : {cache.relative_to(ROOT)}")


# ---------------------------------------------------------------- étape 2
def _find_conda():
    cands = [os.environ.get("CONDA_EXE"), shutil.which("conda")]
    home = Path.home()
    for base in ("anaconda3", "miniconda3", "miniforge3", "mambaforge"):
        for d in (home / base, Path("C:/ProgramData") / base, Path("/opt") / base):
            cands += [d / "Scripts" / "conda.exe", d / "condabin" / "conda.bat", d / "bin" / "conda"]
    return next((str(c) for c in cands if c and Path(c).exists()), None)


def _conda_env_python(conda):
    out = subprocess.run([conda, "env", "list", "--json"], capture_output=True, text=True)
    if out.returncode:
        return None
    for env in json.loads(out.stdout).get("envs", []):
        if Path(env).name == TF1_ENV:
            for py in (Path(env) / "python.exe", Path(env) / "bin" / "python"):
                if py.exists():
                    return str(py)
    return None


def tf1_python() -> str:
    if os.environ.get("TF1_PYTHON"):
        py = os.environ["TF1_PYTHON"]
        if not Path(py).exists():
            raise StepError(f"TF1_PYTHON={py} n'existe pas.")
        return py
    conda = _find_conda()
    if conda is None:
        raise StepError("conda introuvable : l'étape TF1 exige un environnement Python 3.7 + TensorFlow 1.15 séparé. "
                        "Installer Miniconda puis relancer, ou définir TF1_PYTHON=<python de l'environnement TF1> "
                        "(voir reproduction_tf1/README.md).")
    py = _conda_env_python(conda)
    if py is None:
        print(f"environnement conda `{TF1_ENV}` absent : création depuis reproduction_tf1/environment_tf1.yml …", flush=True)
        run([conda, "env", "create", "-f", ROOT / "reproduction_tf1" / "environment_tf1.yml"], "création de l'environnement snn_tf1")
        py = _conda_env_python(conda)
        if py is None:
            raise StepError(f"environnement `{TF1_ENV}` toujours introuvable après sa création.")
    return py


def step_tf1():
    py = tf1_python()
    chk = subprocess.run([py, "-c", "import tensorflow as tf, gdown; print(tf.__version__)"], capture_output=True, text=True)
    if chk.returncode or not chk.stdout.strip().startswith("1.15"):
        raise StepError(f"{py} n'a pas TensorFlow 1.15 + gdown ({(chk.stdout + chk.stderr).strip()[-300:]}). "
                        "Recréer l'environnement : conda env create -f reproduction_tf1/environment_tf1.yml")
    print(f"Python TF1 : {py} (TensorFlow {chk.stdout.strip()})")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    env.pop("PUMP_STRICT", None)
    run([py, "-u", ROOT / "reproduction_tf1" / "run_tf1.py"], "reproduction TensorFlow 1 de [A1] (SNN_S, SNN, DNN ; 5 graines)", env=env)


# ---------------------------------------------------------------- étape 3
def step_mapping():
    run([sys.executable, "-u", ROOT / "reproduction_tf1" / "extract_coin_mapping.py"],
        "table coin2id_a1.csv (nécessite les fichiers train_sample/test_sample téléchargés par l'étape tf1)")


# ---------------------------------------------------------------- étape 4
def step_notebooks(only=None, partie=None):
    import nbformat
    from nbclient import NotebookClient
    kernel = project_kernel()
    print(f"Python utilisé : {sys.executable}")
    selected = [p for p in NOTEBOOKS
                if (not only or any(p.name.startswith(o) for o in only))
                and (not partie or p.parent.name.startswith(f"partie{partie}"))]
    if not selected:
        raise StepError(f"aucun notebook ne correspond à --only {only} / --partie {partie}")
    for path in selected:
        t = time.time()
        print(f"▶ {path.parent.name}/{path.name} …", flush=True)
        nb = nbformat.read(path, as_version=4)
        n_code = sum(c.cell_type == "code" for c in nb.cells)
        state = {"i": 0, "t": time.time()}

        def on_start(cell, cell_index):          # affiche la progression : on voit que ça avance
            if cell.cell_type == "code":
                state["i"] += 1
                state["t"] = time.time()
                first = cell.source.strip().splitlines()[0][:60] if cell.source.strip() else ""
                print(f"    cellule {state['i']}/{n_code} : {first}", flush=True)

        def on_done(cell, cell_index, execute_reply):
            if cell.cell_type == "code":
                print(f"      ok ({time.time() - state['t']:.0f} s)", flush=True)

        try:
            NotebookClient(nb, timeout=None, kernel_name=kernel,
                           on_cell_start=on_start, on_cell_executed=on_done,
                           resources={"metadata": {"path": str(path.parent)}}).execute()
        except Exception as e:
            nbformat.write(nb, path)              # on garde la sortie de la cellule fautive pour le diagnostic
            last = str(e).strip().splitlines()[-1][:300] if str(e).strip() else repr(e)
            raise StepError(f"notebook {path.parent.name}/{path.name} en erreur : {last} "
                            "(ouvrir le notebook pour voir la cellule fautive)")
        nbformat.write(nb, path)
        print(f"  ✓ {time.time() - t:.0f} s", flush=True)


# ---------------------------------------------------------------- étape 5
def step_figures():
    """Copie dans rapport_latex/figures les figures citées par main.tex (\\fig{nom} ou \\includegraphics)."""
    tex = (ROOT / "rapport_latex" / "main.tex").read_text(encoding="utf-8")
    names = sorted(set(re.findall(r"\\fig(?:\[[^\]]*\])?\{([^}]+)\}", tex)) |
                   set(Path(n).stem for n in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex) if "#" not in n))
    dst = ROOT / "rapport_latex" / "figures"
    dst.mkdir(parents=True, exist_ok=True)
    names = sorted(set(names) | {p.stem for p in dst.glob("*.png")})   # on rafraîchit aussi les copies non citées
    missing = []
    for n in names:
        src = next((p for p in (ROOT / "results").glob(f"*/figures/{n}.png")), None)
        if src is None:
            missing.append(n)
            continue
        shutil.copy2(src, dst / f"{n}.png")
    if missing:
        raise StepError(f"figures citées par le rapport mais non produites : {', '.join(missing)}")
    print(f"{len(names)} figures du rapport copiées dans rapport_latex/figures/")


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):          # journaux lisibles (accents) même si la console Windows est en cp1252
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="*", choices=STEPS, help="étapes à exécuter (défaut : toutes)")
    ap.add_argument("--no-download", action="store_true", help="sauter l'étape data (données déjà téléchargées)")
    ap.add_argument("--only", nargs="*", help="notebooks à exécuter, ex. --only 07 08 (implique --steps notebooks)")
    ap.add_argument("--partie", choices=["1", "2"], help="notebooks d'une seule partie (implique --steps notebooks)")
    args = ap.parse_args()

    if os.environ.get("PUMP_DEMO") == "1":
        sys.exit("ERREUR : PUMP_DEMO=1 (données simulées). La chaîne du rapport doit tourner sur les données réelles.")
    steps = args.steps or (["notebooks"] if (args.only or args.partie) else list(STEPS))
    if args.no_download and "data" in steps:
        steps.remove("data")
    os.environ["PUMP_STRICT"] = "1"
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    t0 = time.time()
    print(f"Étapes : {' -> '.join(steps)}", flush=True)
    try:
        for s in STEPS:
            if s not in steps:
                continue
            print(f"\n===== étape {s} =====", flush=True)
            t = time.time()
            if s == "notebooks":
                step_notebooks(args.only, args.partie)
            else:
                globals()[f"step_{s}"]()
            print(f"===== étape {s} terminée ({time.time() - t:.0f} s) =====", flush=True)
    except StepError as e:
        print(f"\n✗ ÉCHEC : {e}", file=sys.stderr, flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    print(f"\n✓ Terminé en {(time.time() - t0) / 60:.0f} min : results/partie1_expertise, results/partie2_modelisation, "
          "rapport_latex/figures")
