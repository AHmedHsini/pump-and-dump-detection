"""Reprise de la reproduction TF1 après un entraînement déjà terminé.

    python reproduction_tf1/reprendre_tf1.py                    # évalue SNN_S (déjà entraîné), puis entraîne+évalue SNN et DNN
    python reproduction_tf1/reprendre_tf1.py --eval-only snn_s  # évalue seulement les modèles listés

Même logique que run_tf1.py, mais :
 - n'entraîne pas un modèle dont les 30 checkpoints existent déjà (--eval-only) ;
 - écrit 08b_snn_tf1.csv après CHAQUE modèle (résultats partiels disponibles tôt).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tf1 as R  # noqa: E402


def evaluate(model_name):
    arch = "dnn" if model_name == "dnn" else "snn"
    R.set_embedding("wv" if model_name == "snn_s" else "learned")
    common = [f"--model={arch}", "--max_seq_length=8", f"--checkpointDir=ckpt_{model_name}"]
    out = R.sh([sys.executable, "run_eval.py", *common], cwd=R.SEQ, log=R.HERE / f"log_eval_{model_name}.txt")
    return R.parse(out)


def row_pair(m, rows):
    import pandas as pd
    rows = pd.DataFrame(rows)
    last = rows.sort_values("epoch").iloc[-1]
    best = rows.loc[rows["HR@10"].idxmax()]
    keep = lambda r: {k: r[k] for k in rows.columns if k.startswith("HR@") or k == "AUC"}
    return [{"modèle": f"{m.upper()} TF1 (époque {int(last.epoch)}, protocole)", **keep(last)},
            {"modèle": f"{m.upper()} TF1 (meilleure époque {int(best.epoch)} sur le test, comme [A1])", **keep(best)}]


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", nargs="*", default=["snn_s"])
    ap.add_argument("--train", nargs="*", default=["snn", "dnn"])
    a = ap.parse_args()
    table = []
    try:
        for m in a.eval_only + a.train:
            rows = evaluate(m) if m in a.eval_only else R.run(m)
            if not rows:
                print(f"aucun résultat lu pour {m}")
                continue
            table += row_pair(m, rows)
            R.OUT.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(table).round(3).to_csv(R.OUT / "08b_snn_tf1.csv", index=False)
            print(pd.DataFrame(table).round(3).to_string(index=False), flush=True)
    finally:
        R.set_embedding("wv")   # remet le code original de [A1]
    print("-> results/partie2_modelisation/tables/08b_snn_tf1.csv")
