# s-dsCellNet: Spatiotemporal Cell-Cell Communication Framework

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![University of Dhaka](https://img.shields.io/badge/University-Dhaka-green)](https://du.ac.bd)
[![Thesis](https://img.shields.io/badge/Degree-MSc%20CSE-red)](thesis/)

> **MSc Thesis** — Department of Computer Science and Engineering, University of Dhaka

---

## 📌 Overview

**s-dsCellNet** is a novel spatiotemporal framework for inferring **Cell-Cell Communication (CCC)** networks from spatial transcriptomics data. It extends the dsCellNet framework by integrating four key components that no existing method combines:

| Component | Method | Equation |
|---|---|---|
| 🗺️ Spatial Constraint | Gaussian kernel | `S_ij = exp(-d²_ij / σ²)` |
| 🧠 GNN Encoder | GCNConv (3-layer) | `z_s = f_enc(x*_s)` |
| ⏱️ Temporal Dynamics | SDE (Euler-Maruyama) | `dz(t) = F(z,t)dt + √(2D)dW(t)` |
| 🚀 State Transitions | Sinkhorn OT | `T̃ = T · K(‖Y_s − Y_s'‖)` |

### 🔑 Core Equation

```
CCC_ij(t) = I_ij(t)  ×  S_ij  ×  h(dz_j/dt)
             ───────     ─────     ───────────
             L-R score   Spatial   Receptivity
```

---

## 📊 Key Results

| Metric | s-dsCellNet | CellChat | CellPhoneDB | NATMI | dsCellNet |
|---|---|---|---|---|---|
| **Spatial Validity** | **87.3%** | 0.1% | 0.0% | 0.0% | 0.0% |
| **Biomarker Recovery** | **100%** | 0% | 0% | 0% | 100% |
| **RF Gene Accuracy** | **1.000** | — | — | — | — |
| **RF CCC Accuracy** | **0.939** | — | — | — | — |
| **Moran's I** | **0.103*** | — | — | — | — |
| Total Interactions | 520 | 4,036 | 4,036 | 4,036 | 520 |

*p < 0.01 (permutation test)

---

## 🔬 Top Spatiotemporal Biomarkers

| L-R Pair | Sender → Receiver | log2FC | Biological Meaning |
|---|---|---|---|
| ERBB4 → NTRK2 | OPC → OPC | **+32.4** | Myelination repair (new in aging) |
| APOE → TGFBR2 | Microglia → Microglia | **+29.2** | TGF-β neuroinflammation |
| SPP1 → FLT1 | Microglia → Microglia | **+28.2** | Angiogenic signaling |
| FLT1 → APOE | Microglia → Microglia | **+28.1** | VEGFR-lipid homeostasis |
| ERBB4 → NTRK2 | Endothelial → Endothelial | **-28.4** | Vascular signal (lost in aging) |

---

## 🏗️ Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    s-dsCellNet Pipeline                      │
├──────────────┬──────────────────┬──────────────┬────────────┤
│  Input Data  │ Spatial Process  │  Core Model  │   Output   │
│              │                  │              │            │
│ • L-R Pairs  │ • QC & Normalize │ • I_ij(t)    │ • G(t)     │
│ • Coords (Y) │ • Spatial Graph  │ • S_ij kernel│ • Rewiring │
│ • Expr (X)   │ • NNLS (Θ)      │ • SDE + h()  │ • Biomarkers│
│              │ • GNN Encoder    │ • OT (T̃)    │ • Validation│
└──────────────┴──────────────────┴──────────────┴────────────┘
```

---

## 📁 Repository Structure

```
s-dsCellNet-Thesis/
│
├── 📄 thesis/
│   └── s_dsCellNet_Q1_Thesis.docx      # Full MSc thesis (70-75 pages)
│
├── 🖼️ figures/
│   ├── pipeline_figure.png              # Complete pipeline overview
│   ├── umap_annotated.png               # Cell type annotation
│   ├── ccc_networks.png                 # CCC networks + rewiring
│   ├── sde_trajectories.png             # Temporal dynamics
│   ├── optimal_transport.png            # OT transitions
│   ├── receptivity.png                  # Spatial receptivity
│   ├── validation.png                   # 5-way validation
│   ├── rf_10fold.png                    # RF 10-fold CV
│   ├── full_comparison.png              # Method comparison
│   ├── fig_expression_go.png            # Expression + GO
│   ├── interpretation_prediction.png    # Interpretation
│   └── ...                              # 54 total figures
│
├── 📊 data/
│   ├── ccc_developing.csv               # Developing CCC (392 interactions)
│   ├── ccc_aging.csv                    # Aging CCC (128 interactions)
│   └── rewiring_results.csv             # Rewiring analysis (488 rows)
│
└── 📖 README.md
```

---

## 📦 Datasets

| Dataset | Technology | Brain Region | Cells | Cell Types | Source |
|---|---|---|---|---|---|
| Developing | MERFISH | Mouse Visual Cortex | 7,748 | 7 | Allen Brain Cell Atlas (AWS) |
| Aging | snRNA-seq | Human MTG (SEA-AD) | 20,000 | 4 | Allen Brain Map |

Both datasets are **freely available** without login.

---

## 🛠️ Installation

```bash
# Core packages
pip install scanpy squidpy anndata

# Deep learning
pip install torch torch-geometric

# Optimal transport
pip install POT

# Machine learning & stats
pip install scikit-learn scipy networkx

# CCC comparison
pip install liana

# Gene ID conversion
pip install mygene
```

---

## 🧬 Cell Types Analyzed

**Developing Brain (7 types):**
`Neuron` · `Astrocyte` · `Endothelial` · `Progenitor` · `Neuron_Progenitor` · `Oligodendrocyte` · `Proliferating`

**Aging Brain (4 types):**
`Astrocyte` · `Microglia` · `OPC` · `Oligodendrocyte`

---

## 📐 Mathematical Framework

### Spatial Constraint
$$S_{ij} = \exp\left(-\frac{d_{ij}^2}{\sigma^2}\right), \quad \sigma = Q_{25}(\{d_{ij}\})$$

### GNN Encoder
$$H_s^{(l+1)} = \text{ELU}\left(\sum_{s' \in \mathcal{N}(s)} \frac{1}{c_{ss'}} W^{(l)} H_{s'}^{(l)}\right)$$

### CCC Strength
$$\text{CCC}_{ij}(t) = I_{ij}(t) \times S_{ij} \times h\left(\frac{dz_j}{dt}\right)$$

### Rewiring
$$\log_2\text{FC}_{ij} = \log_2\frac{\text{CCC}_{ij}(\text{aging}) + \varepsilon}{\text{CCC}_{ij}(\text{developing}) + \varepsilon}$$

---

## ✅ Validation Summary

| Validation Method | Result | Status |
|---|---|---|
| Spatial Autocorrelation (Moran's I) | I = 0.103, p < 0.01 | ✅ Pass |
| Literature Biomarker Recovery | 5/5 (100%) | ✅ Pass |
| Network Connectivity | Both connected | ✅ Pass |
| RF Gene Classification (10-fold) | 1.000 ± 0.000 | ✅ Pass |
| RF CCC Classification (10-fold) | 0.939 ± 0.010 | ✅ Pass |
| GNN Reconstruction R² | 0.337 | ⚠️ Moderate |

---

## 🎓 Thesis Information

```
Title:       s-dsCellNet: A Spatiotemporal Framework for Cell-Cell
             Communication Network Inference in the Developing and
             Aging Brain Isocortex Using Spatial Transcriptomics

Degree:      Master of Science in Computer Science and Engineering
University:  University of Dhaka
Department:  Computer Science and Engineering
Supervisor:  Professor [Supervisor Name]
Year:        2025
Pages:       70-75
References:  57
```

---

## 📚 Citation

```bibtex
@mastersthesis{sdscellnet2025,
  title      = {s-dsCellNet: A Spatiotemporal Framework for Cell-Cell
                Communication Network Inference in the Developing and
                Aging Brain Isocortex Using Spatial Transcriptomics},
  author     = {[Student Name]},
  school     = {University of Dhaka},
  department = {Computer Science and Engineering},
  year       = {2025},
  type       = {Master of Science Thesis}
}
```

---

## 📄 License

This project is licensed under the **MIT License**.

---

## 🙏 Acknowledgements

- Allen Institute for Brain Science (ABC Atlas + SEA-AD datasets)
- Scanpy, PyTorch Geometric, POT, LIANA developers
- University of Dhaka, Dept. of CSE

