"""Extra analyses – convergence speed & filter viz – using already saved logs/checkpoints."""

import sys
sys.path.insert(0, "..")   # so we can import from code/
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import json
import numpy as np
from models import build_model

RESULTS_DIR = Path(__file__).parent.parent / "results"
BLOCK_TYPES = ["plain", "identity", "projection", "concat"]
BLOCK_LABELS = {"plain":"Plain", "identity":"Identity",
                "projection":"Projection", "concat":"Concat"}

def convergence_speed_table(depths, seed=42, threshold=80.0):
    print(f"\nEpochs to reach {threshold}% test accuracy")
    for depth in depths:
        for bt in BLOCK_TYPES:
            run = f"resnet{depth}_{bt}_seed{seed}"
            log_path = RESULTS_DIR / run / "log.json"
            if not log_path.exists():
                print(f"ResNet-{depth:>3} {bt}  no data")
                continue
            with open(log_path) as f:
                h = json.load(f)
            accs = h["test_acc"]
            ep = next((i+1 for i,a in enumerate(accs) if a>=threshold), None)
            print(f"  ResNet-{depth:>3} {bt:<12}  {ep if ep else '>164'}")

def visualize_first_layer_filters(depth, block_type, seed=42):
    ckpt = RESULTS_DIR / f"resnet{depth}_{block_type}_seed{seed}" / "best_model.pth"
    if not ckpt.exists():
        print(f"No checkpoint for {block_type}")
        return
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(depth, block_type).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    w = model.conv1.weight.data.cpu().numpy()
    fig, axes = plt.subplots(4,4,figsize=(6,6))
    for i,ax in enumerate(axes.flat):
        if i < w.shape[0]:
            f = w[i]; f = (f-f.min())/(f.max()-f.min()+1e-8)
            ax.imshow(f.transpose(1,2,0))
        ax.axis('off')
    fig.suptitle(f"First-layer filters – {block_type} ResNet-{depth}")
    path = RESULTS_DIR / f"filters_{depth}_{block_type}.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {path}")

if __name__ == "__main__":
    depths = [20, 56, 110]
    seed = 42

    # Convergence table
    convergence_speed_table(depths, seed)

    # Filter viz for a few combos
    for d in depths:
        for bt in ["plain", "identity"]:
            visualize_first_layer_filters(d, bt, seed)