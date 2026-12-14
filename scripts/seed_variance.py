"""How much does the validation ROC-AUC move with the model seed? (the data split is fixed)

    python scripts/seed_variance.py [stratified|group]

Reads results/<split>/predictions/<model>/seed*/validation_predictions.csv, scores every seed with the
independent evaluator, and also the mean of M1 and M3 seed by seed (same seed number for both).
Writes results/<split>/seed_variance.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere, no install needed

import numpy as np
import pandas as pd

from mirna_eval import align, load_answers, load_predictions
from mirna_eval.metrics import compute_metrics

split = sys.argv[1] if len(sys.argv) > 1 else "stratified"
root = Path("results") / split
answers = load_answers(root / "validation_answers.csv")


def seeds(model):
    found = {}
    for path in sorted((root / "predictions" / model).glob("seed*/validation_predictions.csv")):
        ids, labels, probabilities = align(load_predictions(path), answers)
        found[int(path.parent.name.removeprefix("seed"))] = probabilities
    return labels, found


labels, m1 = seeds("m1_features_gbm")
_, m3 = seeds("m3_complementarity_cnn")
runs = {"M1": m1, "M3": m3, "mean of M1 and M3 (same seed)": {s: (m1[s] + m3[s]) / 2 for s in sorted(set(m1) & set(m3))}}
rows = []
for name, per_seed in runs.items():
    values = {s: compute_metrics(labels, p)["roc_auc"] for s, p in per_seed.items()}
    rows.append({"model": name, "seeds": " ".join(map(str, values)), "n_seeds": len(values),
                 "roc_auc_mean": np.mean(list(values.values())), "roc_auc_sd": np.std(list(values.values()), ddof=1) if len(values) > 1 else float("nan"),
                 "roc_auc_min": min(values.values()), "roc_auc_max": max(values.values()),
                 "per_seed": " ".join(f"{v:.4f}" for v in values.values())})
table = pd.DataFrame(rows)
table.to_csv(root / "seed_variance.csv", index=False)
print(table.round(4).to_string(index=False))
