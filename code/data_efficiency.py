#!/usr/bin/env python3
"""
Data-efficiency experiment:
Train Plain-20 vs ResNet-20 on subsets of CIFAR-10 (10%, 50%, 100%)
and produce an accuracy-vs-fraction plot.
Uses the existing models/ package from the main project.
"""
import os, json, time, random, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Reuse the project's model builder
from models import build_model

PROJECT_DIR = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
(RESULTS_DIR / "figures").mkdir(exist_ok=True)

# Quick-run settings (you can adjust)
FRACTIONS = [0.10, 0.50, 1.00]
EPOCHS = 50          # 50 epochs gives a clear trend in ~30 min on MPS/GPU
BATCH_SIZE = 128
SEED = 42

def get_loaders(fraction, seed, data_dir="./data"):
    norm = transforms.Normalize([0.4914, 0.4822, 0.4465],
                                [0.2023, 0.1994, 0.2010])
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        norm
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        norm
    ])
    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_tf)

    # Stratified subsampling
    rng = random.Random(seed)
    targets = np.array(full_train.targets)
    indices = []
    for c in range(10):
        c_idx = np.where(targets == c)[0].tolist()
        k = max(1, int(len(c_idx) * fraction))
        indices.extend(rng.sample(c_idx, k))
    subset = Subset(full_train, indices)

    train_loader = DataLoader(subset, batch_size=min(BATCH_SIZE, len(subset)),
                              shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=256,
                             shuffle=False, num_workers=0)
    return train_loader, test_loader, len(subset)

def train_one(arch, fraction, epochs):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training {arch} on {fraction:.0%} data ({epochs} epochs)...")
    torch.manual_seed(SEED)
    train_ldr, test_ldr, n_train = get_loaders(fraction, SEED)
    model = build_model(20, arch).to(device)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                    weight_decay=1e-4, nesterov=True)
    crit = nn.CrossEntropyLoss()
    best = 0.0
    for ep in range(1, epochs+1):
        # Simplified LR schedule for quick run
        if ep in [41, 48]:
            for g in opt.param_groups:
                g['lr'] *= 0.1
        model.train()
        for x, y in train_ldr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_ldr:
                x, y = x.to(device), y.to(device)
                out = model(x)
                correct += out.argmax(1).eq(y).sum().item()
                total += y.size(0)
        acc = 100.0 * correct / total
        if acc > best:
            best = acc
    print(f"  Best acc: {best:.2f}%")
    return {"arch": arch, "fraction": fraction, "best_acc": best, "n_train": n_train}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--fractions", nargs="+", type=float, default=FRACTIONS)
    args = parser.parse_args()

    results = []
    for frac in args.fractions:
        for arch in ["plain", "identity"]:
            res = train_one(arch, frac, args.epochs)
            results.append(res)

    # Save results
    with open(RESULTS_DIR / "data_efficiency.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    styles = {
        "identity": {"color": "#2ecc71", "marker": "o", "linestyle": "-", "label": "ResNet-20 (identity)"},
        "plain":    {"color": "#e74c3c", "marker": "s", "linestyle": "--", "label": "Plain-20 (no skip)"}
    }
    plt.figure(figsize=(8, 5))
    for arch, sty in styles.items():
        pts = sorted([r for r in results if r["arch"] == arch], key=lambda x: x["fraction"])
        f = [p["fraction"] for p in pts]
        a = [p["best_acc"] for p in pts]
        plt.plot(f, a, color=sty["color"], marker=sty["marker"], linestyle=sty["linestyle"],
                 linewidth=2.5, markersize=8, label=sty["label"])
    plt.xlabel("Fraction of CIFAR-10 training data", fontsize=12)
    plt.ylabel("Test Accuracy (%)", fontsize=12)
    plt.title("Data Efficiency: ResNet vs Plain (ResNet-20, 50 epochs)", fontsize=14)
    plt.gca().xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plot_path = RESULTS_DIR / "figures" / "data_efficiency_curve.png"
    plt.savefig(plot_path, dpi=150)
    print(f"Figure saved to {plot_path}")

if __name__ == "__main__":
    main()