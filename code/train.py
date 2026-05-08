"""
train.py — Training loop for ResNet CIFAR-10 ablation study.
 
Matches He et al. (2016) hyperparameters exactly:
  - SGD, momentum=0.9, weight_decay=1e-4, nesterov=True
  - LR schedule: 0.1 → 0.01 at epoch 82 → 0.001 at epoch 123, end at 164
  - Batch size: 128
  - Data augmentation: random crop (pad 4), horizontal flip
 
Usage:
  python train.py --depth 20 --block identity --seed 42
  python train.py --depth 110 --block plain --seed 42
"""
 
import os, time, argparse, json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from models import build_model
 
EPOCHS       = 164
BATCH_SIZE   = 128
BASE_LR      = 0.1
MOMENTUM     = 0.9
WEIGHT_DECAY = 1e-4
LR_SCHEDULE  = {82: 0.01, 123: 0.001}
RESULTS_DIR  = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
 
def get_dataloaders(data_dir="./data", num_workers=2):
    normalize = transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_set = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    test_set  = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,shuffle=True, num_workers=2,pin_memory=False)  # MPS doesn't need it
    test_loader  = DataLoader(test_set,  batch_size=100,shuffle=False, num_workers=2,pin_memory=False)
    return train_loader, test_loader
 
def compute_gradient_norms(model):
    norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None and ("conv" in name or "fc" in name):
            norms[name] = param.grad.norm(2).item()
    return norms
 
def adjust_lr(optimizer, epoch):
    for milestone, new_lr in LR_SCHEDULE.items():
        if epoch == milestone:
            for g in optimizer.param_groups:
                g["lr"] = new_lr
            print(f"  [LR] Epoch {epoch}: lr → {new_lr}")
 
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    grad_accum = {}
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        batch_norms = compute_gradient_norms(model)
        for k, v in batch_norms.items():
            grad_accum[k] = grad_accum.get(k, 0.0) + v
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total   += inputs.size(0)
    n_batches = len(loader)
    mean_norms = {k: v / n_batches for k, v in grad_accum.items()}
    return total_loss / total, 100.0 * correct / total, mean_norms
 
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total   += inputs.size(0)
    return total_loss / total, 100.0 * correct / total
 
def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    model = build_model(args.depth, args.block).to(device)
    print(f"Model: {model}")
    train_loader, test_loader = get_dataloaders()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=BASE_LR,
                          momentum=MOMENTUM, weight_decay=WEIGHT_DECAY, nesterov=True)
    run_name  = f"resnet{args.depth}_{args.block}_seed{args.seed}"
    save_dir  = RESULTS_DIR / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path  = save_dir / "log.json"
    ckpt_path = save_dir / "best_model.pth"
 
    history = {
        "train_loss": [], "train_acc": [],
        "test_loss":  [], "test_acc":  [],
        "grad_norms": [],
        "config": vars(args)
    }
    best_acc = 0.0
    t0 = time.time()
 
    for epoch in range(1, EPOCHS + 1):
        adjust_lr(optimizer, epoch)
        tr_loss, tr_acc, grad_norms = train_one_epoch(model, train_loader, criterion, optimizer, device)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        history["grad_norms"].append(grad_norms)
        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), ckpt_path)
        if epoch % 10 == 0 or epoch == 1:
            elapsed = (time.time() - t0) / 60
            print(f"Epoch {epoch:3d}/{EPOCHS} | Train loss {tr_loss:.4f} acc {tr_acc:.2f}% | "
                  f"Test loss {te_loss:.4f} acc {te_acc:.2f}% | Best {best_acc:.2f}% | {elapsed:.1f}min")
 
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    total_time = (time.time() - t0) / 60
    print(f"\nDone! Best test acc: {best_acc:.2f}% | Total time: {total_time:.1f}min")
    print(f"Results saved to: {save_dir}")
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=20, choices=[20, 56, 110])
    parser.add_argument("--block", type=str, default="identity",
                        choices=["plain", "identity", "projection", "concat"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./data")
    args = parser.parse_args()
    main(args)