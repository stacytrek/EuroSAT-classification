"""Спільні функції: дані, спліт, метрики. Датасет: EuroSAT (RGB, 64x64, 10 класів)."""
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

SPLIT_SEED = 0  # спліт фіксований для всіх моделей і всіх seed


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_arrays():
    """Повертає X (N,64,64,3 uint8), y (N,), список назв класів. Кешує в data/."""
    cache = DATA / "eurosat_64.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], [str(c) for c in d["classes"]]
    from torchvision.datasets import EuroSAT
    ds = EuroSAT(root=str(DATA), download=True)
    X = np.stack([np.asarray(img.convert("RGB")) for img, _ in ds])
    y = np.array(ds.targets)
    np.savez_compressed(cache, X=X, y=y, classes=np.array(ds.classes))
    return X, y, list(ds.classes)


def get_splits(y):
    """Стратифікований спліт 70/15/15. Однаковий для всіх моделей."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SPLIT_SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SPLIT_SEED)
    return tr, va, te


def evaluate(name, seed, y_true, y_pred, proba, classes, n_params, train_seconds, extra=None):
    """Рахує метрики на тесті й зберігає results/metrics_<name>_seed<seed>.json."""
    res = {
        "model": name,
        "seed": seed,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "auc_roc_macro": float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro")),
        "params": int(n_params),
        "train_seconds": float(train_seconds),
        "classes": classes,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(y_true, y_pred, target_names=classes, output_dict=True),
    }
    if extra:
        res.update(extra)
    (RESULTS / f"metrics_{name}_seed{seed}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(RESULTS / f"preds_{name}_seed{seed}.npy", np.stack([y_true, y_pred]))
    print(f"[{name} seed={seed}] acc={res['accuracy']:.4f} "
          f"f1_macro={res['f1_macro']:.4f} auc={res['auc_roc_macro']:.4f} "
          f"time={train_seconds:.1f}s params={n_params:,}")
    return res
