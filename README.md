# 2D and 3D deep learning segmentation of alveolar clefts on CT/CBCT

Code for the article *Deep Learning Segmentation and Volume Estimation of Alveolar Clefts on CT/CBCT: A Comparison of 2D and 3D Approaches*

## Contents

| Folder | Content |
|---|---|
| `cleft2d/` | 2D U-Net: configuration, model, training (patient-level 5-fold cross-validation), prediction and plane combination (major vote, union) |
| `evaluation/` | DSC, HD95, ASSD, volume agreement (Bland–Altman, ICC), per-cleft analysis, paired Wilcoxon tests with Holm correction |
| `configs/datasets.json` | Case IDs of Datasets 1–5 and of the main and additional test sets |

Case IDs are pseudonymous study numbers (`patient<N>.nii.gz`); they contain no patient
information.

## Installation

Tested with Python [3.11] on Ubuntu (WSL2) and an NVIDIA GPU.

```bash
git clone https://github.com/anikaha/cleft-2d-vs-3d.git
cd cleft-2d-vs-3d
pip install -r requirements.txt
```