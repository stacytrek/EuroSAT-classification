"""Моделі 2 і 3 (нейромережі):
--model cnn          невелика CNN з нуля (~0.3 млн параметрів), вхід 64x64
--model convnext_tiny  ConvNeXt-Tiny, попередньо навчена на ImageNet, вхід 128x128
--model resnet18     (запасний варіант) ResNet-18, pretrained, вхід 128x128
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import evaluate, get_splits, load_arrays, set_seed

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["cnn", "convnext_tiny", "resnet18"], required=True)
p.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
p.add_argument("--epochs", type=int, default=None)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=None)
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = args.epochs or (15 if args.model == "cnn" else 5)
LR = args.lr or (1e-3 if args.model == "cnn" else 2e-4)
SIZE = 64 if args.model == "cnn" else 128

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def small_cnn(n_cls):
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128),  # 64->4
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_cls))


def build(n_cls):
    if args.model == "cnn":
        return small_cnn(n_cls)
    import torchvision.models as tvm
    if args.model == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_cls)
    else:
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, n_cls)
    return m


def prep(xb, train):
    """uint8 (B,64,64,3) -> нормалізований float (B,3,SIZE,SIZE); аугментації на GPU."""
    x = xb.to(dev).permute(0, 3, 1, 2).float() / 255.0
    if train:  # горизонтальний і вертикальний фліп, окремо для кожного зображення
        for dim in (3, 2):
            m = torch.rand(x.size(0), device=dev) < 0.5
            x = torch.where(m[:, None, None, None], x.flip(dim), x)
    if SIZE != x.shape[-1]:
        x = F.interpolate(x, size=SIZE, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model, X, idx):
    model.eval()
    out = []
    for i in range(0, len(idx), 256):
        xb = torch.from_numpy(X[idx[i:i + 256]])
        with torch.autocast(dev, enabled=dev == "cuda"):
            out.append(F.softmax(model(prep(xb, False)).float(), 1).cpu())
    return torch.cat(out).numpy()


X, y, classes = load_arrays()
tr, va, te = get_splits(y)
print(f"device={dev}, model={args.model}, epochs={EPOCHS}, lr={LR}, size={SIZE}")

for seed in args.seeds:
    set_seed(seed)
    model = build(len(classes)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    best_acc, best_state, history = -1, None, []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(tr)
        total = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            xb = prep(torch.from_numpy(X[b]), True)
            yb = torch.from_numpy(y[b]).to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(b)
        val_acc = float((predict(model, X, va).argmax(1) == y[va]).mean())
        history.append({"epoch": ep, "train_loss": total / len(perm), "val_acc": val_acc})
        print(f"  seed {seed} epoch {ep}/{EPOCHS}: loss={total/len(perm):.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:  # найкраща епоха за accuracy на валідації
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
    secs = time.time() - t0

    model.load_state_dict(best_state)
    proba = predict(model, X, te)  # тест використовується один раз
    evaluate(args.model, seed, y[te], proba.argmax(1), proba, classes, n_params, secs, extra={"best_val_acc": best_acc, "history": history, "epochs": EPOCHS})
