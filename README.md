# Strict-Inductive Elliptic Bitcoin AML Benchmark

Controlled chronological benchmarking of **tabular feature**, **graph neural network (GCN)**, and **hybrid quantum (4-qubit VQC)** models for illicit Bitcoin transaction detection on the Elliptic dataset.

## Key Findings (72 Audited Runs)

All evaluations use a **strict-inductive chronological split** (no future edges or future labels leak into training or validation) and a prespecified **exact paired sign-flip test with Holm correction** across 10 random seeds.

### 1. Held-Out Test Performance (Time Steps 42–49)

| Model | Runs | Test AUPRC | SD | ROC-AUC | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Histogram Gradient Boosting (HGB) | 1 | **0.5625** | — | 0.8703 | 0.5637 | 0.6678 | 0.4877 |
| Random Forest | 10 | 0.5419 | 0.0040 | 0.8414 | **0.5881** | **0.7823** | 0.4713 |
| MLP | 10 | 0.4749 | 0.0188 | **0.8748** | 0.5255 | 0.6404 | 0.4588 |
| Full-edge GCN | 10 | 0.3260 | 0.0159 | 0.7964 | 0.1884 | 0.1128 | 0.5743 |
| Local-93 Full-edge GCN | 10 | 0.2911 | 0.0240 | 0.7548 | 0.1574 | 0.0903 | 0.6164 |
| No-inter-node-edge GCN | 10 | 0.2529 | 0.0369 | 0.8096 | 0.1841 | 0.1073 | 0.6826 |
| 4-qubit VQC Matched Head | 10 | 0.2522 | 0.0445 | 0.7721 | 0.1477 | 0.0827 | 0.7721 |
| Classical Matched Head | 10 | 0.2466 | 0.0236 | 0.7663 | 0.1223 | 0.0913 | 0.5934 |
| Weighted Logistic Regression | 1 | 0.1997 | — | 0.8556 | 0.2147 | 0.1238 | **0.8064** |

### 2. Prespecified Hypothesis Tests

- **H1 — Graph Edge Contribution (Significant):** Full-edge GCN outperformed the no-inter-node-edge GCN by **+0.0731 AUPRC** (95% bootstrap CI `[0.0537, 0.0941]`, Hedges `gz = 1.946`, exact `p = 0.001953`, Holm `p = 0.003906`), favoring graph edges in **10/10 seeds**.
- **H2 — 4-Qubit VQC Contribution (Null Result):** The 4-qubit VQC head differed from its matched classical head by **+0.0055 AUPRC** (95% CI `[-0.0263, 0.0337]`, Hedges `gz = 0.099`, exact `p = 0.7383`, Holm `p = 0.7383`, **5/10 seeds**). A secondary one-encoder-per-seed robustness check likewise showed a non-significant difference of **+0.0110** (`p = 0.2949`, **6/10 seeds**).
- **Local-93 Feature Sensitivity (Secondary):** Restricting GCN inputs from 165 features to the 93 local features reduced test AUPRC by **-0.0349** (95% CI `[-0.0495, -0.0195]`, exact `p = 0.005859`, Hedges `gz = -1.247`).

## Dataset & Strict-Inductive Splits

- **Source:** Elliptic Bitcoin Dataset — 203,769 transactions, 165 model features, 234,355 directed source edges across time steps `1–49`.

| Split | Time Steps | Labeled Nodes | Within-Period Directed Edges | Licit | Illicit |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 1–34 | 29,894 | 22,898 | 26,432 | 3,462 |
| Validation | 35–41 | 7,829 | 6,509 | 7,154 | 675 |
| Test | 42–49 | 8,841 | 7,217 | 8,433 | 408 |

## Repository Contents

- `bitcoin-notebook.ipynb` — End-to-end audited execution notebook written in **plain PyTorch** (no `torch-geometric` or `pennylane` required) for both graph propagation and the 4-qubit state-vector VQC.
- `results.zip` — Archived outputs from the audited 72-run execution, including `manuscript_values.md`, per-run metrics CSVs, paired statistics JSON, checkpoints, and generated figures.
- `dataset.zip` — Dataset reference archive.

## Reproduction

1. Open `bitcoin-notebook.ipynb` in Kaggle or a local Python 3.10+ environment with PyTorch, scikit-learn, pandas, NumPy, and Matplotlib.
2. Point the dataset path to the raw Elliptic CSV files (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`).
3. Run all cells sequentially. Outputs are written to `./elliptic_final_run/outputs/` (approx. 15–25 minutes on a 2-core CPU; toggle `RUN_ENCODER_ROBUSTNESS = False` for a faster smoke run).
