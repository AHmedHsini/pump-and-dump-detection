"""Régénère TOUS les tableaux et figures du rapport (équivalent de `make all`).

    python run_all.py              # télécharge les données si besoin, puis exécute les 11 notebooks
    python run_all.py --no-download
    python run_all.py --no-download --partie 1     # seulement la Partie I

Les résultats vont dans results/partie1_expertise/ et results/partie2_modelisation/ ; les notebooks sont
ré-exécutés « en place » (on voit les sorties en les ouvrant dans VS Code).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import json
import os

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
# Partie I puis Partie II, notebooks 00 … 10 dans l'ordre
NOTEBOOKS = sorted((p for p in ROOT.glob("notebooks/partie*/[0-9][0-9]_*.ipynb")), key=lambda p: p.name)

def project_kernel() -> str:
    """Noyau Jupyter qui utilise EXACTEMENT le Python qui lance ce script (celui du .venv).

    Sans cela, Jupyter peut prendre un autre Python installé sur la machine (ex. Python 3.14 global)
    où statsmodels, torch… ne sont pas installés -> ModuleNotFoundError dans les notebooks.
    """
    kdir = ROOT / ".jupyter_kernels" / "kernels" / "pumpdump"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python (pump_dump .venv)", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter_kernels") + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    return "pumpdump"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--only", nargs="*", help="ex. --only 07 08")
    ap.add_argument("--partie", choices=["1", "2"], help="exécuter seulement la Partie I ou la Partie II")
    args = ap.parse_args()
    if not args.no_download:
        subprocess.run([sys.executable, str(ROOT / "data" / "download_data.py")], check=True)
    kernel = project_kernel()
    print(f"Python utilisé : {sys.executable}")
    failed = []
    for path in NOTEBOOKS:
        nb_name = path.name
        if args.only and not any(nb_name.startswith(o) for o in args.only):
            continue
        if args.partie and not path.parent.name.startswith(f"partie{args.partie}"):
            continue
        t = time.time()
        print(f"▶ {path.parent.name}/{nb_name} …", flush=True)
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
            print(f"  ✓ {time.time() - t:.0f} s")
        except Exception as e:                    # on continue avec les notebooks suivants
            failed.append(nb_name)
            print(f"  ✗ ERREUR dans {nb_name} : {str(e).splitlines()[-1][:200] if str(e) else e}")
        nbformat.write(nb, path)
    if failed:
        print("⚠️  Notebooks en erreur :", ", ".join(failed), "— ouvrir le notebook pour voir la cellule fautive.")
    print("Terminé : voir results/partie1_expertise et results/partie2_modelisation")
