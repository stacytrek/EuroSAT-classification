"""Модель 1 (проста): Random Forest на пікселях, зменшених до 32x32."""
import argparse
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from common import evaluate, get_splits, load_arrays, set_seed

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
args = p.parse_args()

X, y, classes = load_arrays()
tr, va, te = get_splits(y)

# 64x64 -> 32x32 (усереднення блоків 2x2), далі в плоский вектор 3072 ознак
Xs = X.reshape(len(X), 32, 2, 32, 2, 3).mean(axis=(2, 4)).astype(np.float32) / 255.0
Xf = Xs.reshape(len(X), -1)

for seed in args.seeds:
    set_seed(seed)
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
    t0 = time.time()
    rf.fit(Xf[tr], y[tr])
    secs = time.time() - t0
    proba = rf.predict_proba(Xf[te])
    n_nodes = sum(t.tree_.node_count for t in rf.estimators_)  # "розмір" лісу (параметрів немає)
    evaluate("random_forest", seed, y[te], proba.argmax(1), proba, classes, n_params=0, train_seconds=secs, extra={"tree_nodes": int(n_nodes)})
