"""Додатковий аналіз: precision/recall по класах, accuracy по seed, криві навчання.
Запуск: python extra_analysis.py results
"""
import json, glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1]
M = ["random_forest", "cnn", "convnext_tiny"]
runs = {m: [json.load(open(f)) for f in sorted(glob.glob(f"{R}/metrics_{m}_seed*.json"))] for m in M}
cl = runs["cnn"][0]["classes"]
print("per-seed acc")
for m in M:
    print(m, {r["seed"]: round(r["accuracy"], 4) for r in runs[m]})
print("precision/recall per class (mean over seeds)")
for m in M:
    p = np.mean([[r["report"][c]["precision"] for c in cl] for r in runs[m]], 0)
    rc = np.mean([[r["report"][c]["recall"] for c in cl] for r in runs[m]], 0)
    print(m, "P", [round(x, 3) for x in p]); print(m, "R", [round(x, 3) for x in rc])
print("support", [runs["cnn"][0]["report"][c]["support"] for c in cl])
print("best val acc mean", {m: round(np.mean([r.get("best_val_acc", 0) for r in runs[m]]), 4) for m in M})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
col = {"cnn": "#8FAADC", "convnext_tiny": "#2F5597"}
lab = {"cnn": "CNN з нуля", "convnext_tiny": "ConvNeXt-Tiny"}
for m in ("cnn", "convnext_tiny"):
    v = np.array([[h["val_acc"] for h in r["history"]] for r in runs[m]]) * 100
    l = np.array([[h["train_loss"] for h in r["history"]] for r in runs[m]])
    ep = np.arange(1, v.shape[1] + 1)
    ax[0].plot(ep, v.mean(0), color=col[m], label=lab[m], lw=2)
    ax[0].fill_between(ep, v.min(0), v.max(0), color=col[m], alpha=0.25)
    ax[1].plot(ep, l.mean(0), color=col[m], label=lab[m], lw=2)
    print(m, "val mean by epoch", [round(x, 1) for x in v.mean(0)], "min", [round(x,1) for x in v.min(0)])
    print(m, "loss mean", [round(x, 3) for x in l.mean(0)])
ax[0].set_xlabel("Епоха"); ax[0].set_ylabel("Accuracy на валідації, %"); ax[0].set_ylim(70, 100)
ax[1].set_xlabel("Епоха"); ax[1].set_ylabel("Train loss"); ax[1].set_yscale("log")
for a in ax:
    a.legend(); a.grid(alpha=0.3); a.set_xticks(range(1, 13))
plt.tight_layout(); plt.savefig(f"{R}/training_curves.png", dpi=150)
print("Saved", f"{R}/training_curves.png")
