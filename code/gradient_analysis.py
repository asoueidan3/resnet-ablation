"""
gradient_analysis.py — Post-hoc gradient magnitude analysis.
 
For each trained model (block type × depth), this script:
  1. Loads the best checkpoint
  2. Runs one forward+backward pass on a test batch
  3. Extracts per-layer gradient L2 norms
  4. Plots gradient magnitude vs. layer depth for all 4 block types
 
Usage:
  python gradient_analysis.py --depth 20
  python gradient_analysis.py --depth 56 --all-depths
"""
 
import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from models import build_model
 
RESULTS_DIR = Path(__file__).parent.parent / "results"
BLOCK_TYPES = ["plain", "identity", "projection", "concat"]
BLOCK_COLORS = {"plain": "#e74c3c", "identity": "#2ecc71", "projection": "#3498db", "concat": "#9b59b6"}
BLOCK_LABELS = {"plain": "Plain (no skip)", "identity": "Identity shortcut",
                "projection": "Projection shortcut", "concat": "Concat shortcut (ours)"}
 
def get_grad_norms_single_pass(model, device, num_batches=5):
    normalize = transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])
    loader = DataLoader(
        torchvision.datasets.CIFAR10("./data", train=False, download=True,
                                     transform=transforms.Compose([transforms.ToTensor(), normalize])),
        batch_size=128, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    model.train()
    accum, count = {}, 0
    for inputs, targets in loader:
        if count >= num_batches: break
        inputs, targets = inputs.to(device), targets.to(device)
        model.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None and "weight" in name:
                accum[name] = accum.get(name, 0.0) + param.grad.norm(2).item()
        count += 1
    return {k: v / count for k, v in accum.items()}
 
def load_model_grads(depth, block_type, seed=42, device=None):
    run_name = f"resnet{depth}_{block_type}_seed{seed}"
    ckpt_path = RESULTS_DIR / run_name / "best_model.pth"
    if not ckpt_path.exists():
        print(f"  [SKIP] No checkpoint: {ckpt_path}")
        return None
    model = build_model(depth, block_type).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"  Loaded {run_name}")
    return get_grad_norms_single_pass(model, device)
 
def _layer_order_key(name):
    parts = name.split(".")
    stage_map = {"conv1": (0,), "layer1": (1,), "layer2": (2,), "layer3": (3,)}
    for k, v in stage_map.items():
        if k in parts:
            indices = [int(p) for p in parts if p.isdigit()]
            return v + tuple(indices)
    return (99,)
 
def plot_gradient_norms(depth, all_norms, seed=42):
    fig, ax = plt.subplots(figsize=(12, 5))
    for block_type, norms in all_norms.items():
        if norms is None: continue
        sorted_items = sorted(norms.items(), key=lambda x: _layer_order_key(x[0]))
        layers = [x[0].replace(".weight","") for x in sorted_items]
        values = [x[1] for x in sorted_items]
        ax.plot(range(len(layers)), values,
                label=BLOCK_LABELS[block_type], color=BLOCK_COLORS[block_type],
                linewidth=2, marker="o", markersize=3)
    ax.set_xlabel("Layer index (input → output)", fontsize=12)
    ax.set_ylabel("Gradient L2 norm", fontsize=12)
    ax.set_title(f"Gradient Magnitude per Layer — ResNet-{depth} on CIFAR-10\n"
                 f"(Our extension beyond He et al. Table 6)", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    save_path = RESULTS_DIR / f"gradient_norms_resnet{depth}.png"
    fig.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close(fig)
 
def plot_training_curves(depth, seed=42):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for block_type in BLOCK_TYPES:
        run_name = f"resnet{depth}_{block_type}_seed{seed}"
        log_path = RESULTS_DIR / run_name / "log.json"
        if not log_path.exists(): continue
        with open(log_path) as f:
            h = json.load(f)
        epochs = range(1, len(h["test_acc"]) + 1)
        c = BLOCK_COLORS[block_type]
        axes[0].plot(epochs, h["test_acc"], label=BLOCK_LABELS[block_type], color=c, lw=2)
        axes[1].plot(epochs, h["train_loss"], label=BLOCK_LABELS[block_type], color=c, lw=2)
    axes[0].set_title(f"Test Accuracy — ResNet-{depth}"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].legend(fontsize=10); axes[0].grid(True, alpha=0.3)
    axes[1].set_title(f"Training Loss — ResNet-{depth}"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=10); axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    save_path = RESULTS_DIR / f"training_curves_resnet{depth}.png"
    fig.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.close(fig)

def plot_gradient_over_epochs(depth, seed=42):
    import json, matplotlib.pyplot as plt
    blocks = ["plain", "identity"]  # you can add more
    fig, axes = plt.subplots(1, len(blocks), figsize=(14, 5))
    if len(blocks) == 1:
        axes = [axes]
    for ax, block_type in zip(axes, blocks):
        run_name = f"resnet{depth}_{block_type}_seed{seed}"
        log_path = RESULTS_DIR / run_name / "log.json"
        if not log_path.exists():
            continue
        with open(log_path) as f:
            h = json.load(f)
        grad_log = h["grad_norms"]
        epochs = range(1, len(grad_log) + 1)
        layer_names = list(grad_log[0].keys())
        early_name = next(name for name in layer_names if "conv1.weight" in name)
        late_name  = next(name for name in reversed(layer_names) if "fc.weight" in name or "layer3" in name)
        early_vals = [e[early_name] for e in grad_log]
        late_vals  = [e[late_name] for e in grad_log]
        ax.plot(epochs, early_vals, label="Early (conv1)", lw=2)
        ax.plot(epochs, late_vals, label="Late (fc)", lw=2)
        ax.set_title(f"Gradient norm – {BLOCK_LABELS[block_type]}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("L2 norm")
        ax.legend(); ax.grid(alpha=0.3); ax.set_yscale("log")
    fig.suptitle(f"Gradient norm evolution – ResNet-{depth}")
    fig.tight_layout()
    save_path = RESULTS_DIR / f"grad_epoch_evolution_{depth}.png"
    fig.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")

 
def print_results_table(depths, seed=42):
    print("\n" + "=" * 70)
    print(f"{'Model':<22} {'Block Type':<14} {'Best Test Acc (%)':>17}")
    print("-" * 70)
    for depth in depths:
        for block_type in BLOCK_TYPES:
            run_name = f"resnet{depth}_{block_type}_seed{seed}"
            log_path = RESULTS_DIR / run_name / "log.json"
            if not log_path.exists():
                print(f"  ResNet-{depth:<3}  {block_type:<14}  {'[not trained]':>17}")
                continue
            with open(log_path) as f:
                h = json.load(f)
            best = max(h["test_acc"])
            marker = " ← paper result" if block_type == "identity" else ""
            print(f"  ResNet-{depth:<3}  {block_type:<14}  {best:>14.2f}%{marker}")
        print()
    print("=" * 70)
 
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depths = [20, 56, 110] if args.all_depths else [args.depth]
    for depth in depths:
        print(f"\n=== ResNet-{depth} ===")
        all_norms = {}
        for bt in BLOCK_TYPES:
            all_norms[bt] = load_model_grads(depth, bt, seed=args.seed, device=device)
        plot_gradient_norms(depth, all_norms, seed=args.seed)
        plot_training_curves(depth, seed=args.seed)
    print_results_table(depths, seed=args.seed)
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=20, choices=[20, 56, 110])
    parser.add_argument("--all-depths", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
