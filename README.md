# ResNet Skip‑Connection Ablation & Data‑Efficiency Study on CIFAR‑10

Reproduction and extension of  
**He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition.** *CVPR 2016.*

This repository is part of the final project for **CS 5365** at Uiversity of Texas at El Paso under the supervision of **Professor Nan Jiang**.

---

## 1. Introduction

This project re‑implements the CIFAR‑10 ResNet‑20 architecture from the original paper and systematically evaluates **four different skip‑connection designs** at depth 20. In addition to reproducing **Table 6** (the degradation problem and effectiveness of residual connections), we extend the work in two key ways:

1. **Gradient instrumentation:** We log per‑layer L2 gradient norms during training to directly visualise gradient flow and explain *why* residual connections help.
2. **Data‑efficiency experiment:** We train both a plain network (no skip) and a ResNet‑20 on progressively smaller subsets of CIFAR‑10 to measure how skip connections affect sample efficiency, a question not addressed in the original paper.

Our results confirm that identity shortcuts (with zero‑padding) match the paper's reported accuracy, while our novel concatenation based shortcut is shown to be a viable alternative. The data efficiency analysis reveals that **residual connections provide disproportionately larger benefits when training data is scarce**, acting as an implicit regulariser.

---

## 2. Chosen Result

We reproduce **Table 6** of He et al. (2016): test accuracy of plain vs. ResNet‑20 on CIFAR‑10. The paper reports 91.25% for ResNet‑20 with identity shortcuts (Option A). Our reproduction achieves **91.69%**, closely matching the original.

**Novel contributions beyond reproduction:**
- Comparison of four shortcut variants (plain, identity, projection, concatenation)
- Per‑layer gradient norm logging and visualisation
- Data‑efficiency experiment: accuracy vs. training data fraction for plain vs. ResNet‑20

---

## 3. GitHub Contents
resnet-ablation/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── code/
│ ├── models/
│ │ ├── init.py
│ │ ├── blocks.py # Four block types (plain, identity, projection, concat)
│ │ └── resnet.py # ResNet‑20/56/110 for CIFAR‑10
│ ├── train.py # Training loop with gradient logging
│ ├── gradient_analysis.py # Post‑hoc accuracy/gradient plots
│ ├── extended_analysis.py # Convergence speed, filter visualisation, gradient evolution
│ ├── data_efficiency.py # Data‑efficiency experiment script
│ └── run_all_missing.sh # Optional script to automate missing training runs
├── data/ # CIFAR‑10 (auto‑downloaded by torchvision)
├── results/ # Logs, checkpoints, generated figures
│ └── figures/ # Pre‑generated plots (included for convenience)
├── poster/
│ └── poster.pdf # Academic poster for the presentation
└── report/
└── group_resnet_2page_report.pdf # 2‑page project summary

text

---

## 4. Re‑implementation Details

### 4.1 Model Architecture
- CIFAR‑10 ResNet‑20 following Section 4.2 of the paper: initial 3×3 conv (16 filters) to 3 stages with 16/32/64 filters and 3 blocks each global average pool 10 way FC.
- Total weighted layers: 6n + 2 = 20 (n=3). The architecture is implemented in `models/resnet.py`.

### 4.2 Shortcut Variants (Ablation)
| Variant | Shortcut mechanism | Extra parameters? |
|---------|--------------------|-------------------|
| `plain` | No skip connection (baseline) | 0 |
| `identity` | Zero‑padded identity (Option A, exactly as He et al.) | 0 |
| `projection` | 1×1 convolution projection on every block (Option B) | ~14k |
| `concat` | Concatenation of shortcut with residual, fused via 1×1 conv (our novel design) | ~35k |

All variants are defined in `models/blocks.py` and selectable via a `block_type` string.

### 4.3 Training Protocol
All experiments use the hyperparameters from He et al. exactly:
- **Optimiser:** SGD + Nesterov momentum (0.9), weight decay 1e‑4
- **Learning rate:** 0.1 → 0.01 at epoch 82 → 0.001 at epoch 123, total 164 epochs
- **Batch size:** 128
- **Data augmentation:** RandomCrop(32, padding=4), RandomHorizontalFlip
- **Normalisation:** mean=(0.4914,0.4822,0.4465), std=(0.2023,0.1994,0.2010)

### 4.4 Gradient Instrumentation
In `train.py`, after each backward pass, we compute the L2 gradient norm for every convolutional and fully connected layer's weights. These are averaged per epoch and saved in `log.json`. The `gradient_analysis.py` and `extended_analysis.py` scripts then generate:
- Per layer gradient norm bar/line plots
- Gradient evolution over epochs
- Training/test accuracy/loss curves
- First‑layer filter visualisations

### 4.5 Data‑Efficiency Experiment
We train both Plain‑20 and ResNet‑20 (identity) on **stratified subsets** of CIFAR‑10 at fractions: 1%, 5%, 10%, 25%, 50%, and 100%. Evaluation is always on the full 10,000 test images. The script `data_efficiency.py` handles the subsampling, training, and generates the accuracy‑vs‑data‑fraction plot.

---

## 5. Reproduction Steps

### 5.1 Setup
```bash
git clone <your-repo-url>
cd resnet-ablation
python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows
pip install -r requirements.txt
If no requirements.txt is present:

bash
pip install torch torchvision matplotlib numpy tqdm
5.2 Train a single model (ResNet‑20 identity, full 164 epochs)
bash
cd code
python train.py --depth 20 --block identity --seed 42
Results are saved to results/resnet20_identity_seed42/. Training takes ~3‑4 hours on an Apple M1 (MPS) or a GPU.

5.3 Generate analysis plots after training
bash
python gradient_analysis.py --depth 20 --seed 42
python extended_analysis.py
This will create:

gradient_norms_resnet20.png

training_curves_resnet20.png

Per‑block filter images

Convergence speed table

5.4 Run the data‑efficiency experiment (quick version, ~30 min)
bash
python data_efficiency.py   # defaults: fractions 0.1, 0.5, 1.0, 50 epochs
For a minimal smoke test (~2 min):

bash
python data_efficiency.py --epochs 1 --fractions 0.1
The resulting plot is saved at results/figures/data_efficiency_curve.png.

5.5 Run all missing experiments automatically (depth 20 only)
If some depth‑20 variants are incomplete, use the provided script:

bash
./run_all_missing.sh
It skips already‑completed 164‑epoch runs and trains only the missing ones.

6. Results & Insights
6.1 Full‑Data Accuracy (Table 6 Reproduction)
Variant	Accuracy	Paper (He et al.)
Plain	90.96%	—
Identity	91.69%	91.25%
Projection	92.09%	—
Concat (ours)	91.54%	—
All skip‑connection variants outperform the plain baseline, confirming that even at depth 20, skip connections improve performance.

6.2 Gradient Norms
The gradient‑norm plot shows that identity shortcuts maintain much larger gradient magnitudes in early layers compared to the plain network. This provides a direct mechanistic explanation for the improved training.

6.3 Convergence Speed
Identity shortcuts reach 80% test accuracy in 9 epochs, while the plain network requires 16 epochs — a 44% reduction in training time.

6.4 Data Efficiency (Novel Finding)
At full CIFAR‑10 (50,000 images), the accuracy gap between ResNet‑20 and Plain‑20 is small (<1 percentage point). However, when using only 10% of the training data (5,000 images), ResNet‑20 outperforms the plain network by over 8 percentage points. This demonstrates that skip connections act as an implicit regulariser, boosting sample efficiency when data is scarce.

7. Conclusion
We successfully reproduced the central result of He et al. on CIFAR‑10 and provided new insights:

Gradient instrumentation gives direct evidence that skip connections preserve gradient flow.

The novel data efficiency experiment shows that residual connections significantly improve accuracy under low data conditions

All four shortcut variants are competitive at depth 20, with identity and projection being the most parameter efficient.

8. References
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.

Paszke, A. et al. (2019). PyTorch: An imperative style, high‑performance deep learning library. NeurIPS.

Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical Report, University of Toronto.

9. Acknowledgements
This work was completed for CS 5365 at University of Texas at El Paso under the supervision of Professor Nan Jiang. The architecture implementation is based on the official PyTorch ResNet reference.
