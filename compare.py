"""Збирає results/metrics_*.json у таблицю, графіки порівняння та матриці помилок."""
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS

ORDER = ["random_forest", "cnn", "convnext_tiny", "resnet18"]
runs = defaultdict(list)
for f in RESULTS.glob("metrics_*_seed*.json"):
    r = json.loads(f.read_text(encoding="utf-8"))
    runs[r["model"]].append(r)
models = [m for m in ORDER if m in runs]
classes = runs[models[0]][0]["classes"]


def ms(m, key):
    v = np.array([r[key] for r in runs[m]])
    return v.mean(), v.std()


# ---- таблиця
lines = ["| Модель | Accuracy | AUC-ROC | F1 macro | F1 weighted | Параметри | Навчання, с |","|---|---|---|---|---|---|---|"]
for m in models:
    cells = [f"{ms(m, k)[0]:.4f} ± {ms(m, k)[1]:.4f}"
for k in ("accuracy", "auc_roc_macro", "f1_macro", "f1_weighted")]
    params = f"{runs[m][0]['params']:,}" if runs[m][0]["params"] else "—"
    lines.append(f"| {m} | " + " | ".join(cells) + f" | {params} | {ms(m, 'train_seconds')[0]:.1f} |")
table = "\n".join(lines) + f"\n\n(середнє ± std за {len(runs[models[0]])} seed)\n"
(RESULTS / "summary_table.md").write_text(table, encoding="utf-8")
print(table)

# ---- графік: accuracy / час / параметри
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
acc = [ms(m, "accuracy") for m in models]
ax[0].barh(models, [a[0] * 100 for a in acc], xerr=[a[1] * 100 for a in acc], color="#4472C4")
ax[0].set_xlabel("Accuracy на тесті, %")
ax[0].set_xlim(0, 100)
ax[1].barh(models, [ms(m, "train_seconds")[0] for m in models], color="#8FAADC")
ax[1].set_xscale("log")
ax[1].set_xlabel("Час навчання, с (лог.)")
ax[2].barh(models, [max(runs[m][0]["params"], 1) for m in models], color="#2F5597")
ax[2].set_xscale("log")
ax[2].set_xlabel("Параметри (лог.; RF = 0)")
for a in ax:
    a.invert_yaxis()
plt.tight_layout()
plt.savefig(RESULTS / "metrics_comparison.png", dpi=150)
plt.close()

# ---- матриці помилок (перший seed кожної моделі)
fig, ax = plt.subplots(1, len(models), figsize=(6 * len(models), 5.5))
ax = np.atleast_1d(ax)
for a, m in zip(ax, models):
    cm = np.array(sorted(runs[m], key=lambda r: r["seed"])[0]["confusion_matrix"])
    a.imshow(cm, cmap="Blues")
    a.set_title(f"Матриця: {m}")
    a.set_xticks(range(len(classes)), classes, rotation=60, ha="right", fontsize=8)
    a.set_yticks(range(len(classes)), classes, fontsize=8)
    a.set_xlabel("Передбачено")
    a.set_ylabel("Справжній клас")
    for i in range(len(classes)):
        for j in range(len(classes)):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig(RESULTS / "confusion_matrices.png", dpi=150)
print("Збережено: summary_table.md, metrics_comparison.png, confusion_matrices.png")
