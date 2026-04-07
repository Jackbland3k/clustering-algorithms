# Clustering Algorithm Comparison: K-Means vs HAC

Implements K-Means and Hierarchical Agglomerative Clustering (HAC) **from scratch** using only NumPy, then benchmarks both against each other using a custom Silhouette Score implementation across three independent 3D datasets.

## Results

All three trials used K=3. K-Means outperformed HAC across every trial:

| Trial | K-Means | HAC (Single) | HAC (Complete) |
|---|---|---|---|
| Trial 1 | **0.2559** | -0.1872 | 0.1866 |
| Trial 2 | **0.2522** | -0.0522 | 0.1913 |
| Trial 3 | **0.2535** | 0.0136 | 0.2027 |

Higher Silhouette Score = better-defined clusters. K-Means is more effective on uniformly distributed 3D data.

## Project Overview

1. **Point Generation** — Generates 500 random 3D points per trial using seeded NumPy distributions, then removes outliers via Euclidean distance thresholding
2. **K-Means** — Custom implementation with random centroid initialization, iterative assignment, centroid recomputation, and convergence check
3. **HAC** — Custom implementation supporting both Single Linkage (baseline) and Complete Linkage using pairwise Euclidean distance merging
4. **Silhouette Scoring** — Custom script computes cohesion (a) and separation (b) per point and averages across the dataset

## Tech Stack

- Python, NumPy, Pandas
- openpyxl (for Excel I/O)

## Files

| File | Description |
|---|---|
| `Generating-Points.py` | Generates 500 3D points, detects/removes outliers, exports to Excel |
| `K-Means-Clust-Alg.py` | Custom K-Means clustering implementation |
| `Hierarchical-Alg.py` | Custom HAC with single and complete linkage |
| `Silhouette-Score-Comp.py` | Custom Silhouette Score calculator for all three algorithms |
| `cleaned_3d_points_*.xlsx` | Pre-generated cleaned datasets for trials 1–3 |

## Setup & Usage

```bash
pip install numpy pandas openpyxl
```

**Step 1 — Generate points (or use the provided xlsx files):**
```bash
python Generating-Points.py
```

**Step 2 — Run K-Means (prompts for k value):**
```bash
python K-Means-Clust-Alg.py
```

**Step 3 — Run HAC (prompts for k value):**
```bash
python Hierarchical-Alg.py
```

**Step 4 — Compare Silhouette Scores:**
```bash
python Silhouette-Score-Comp.py
```

> **Note:** Each script has a hardcoded filename (e.g. `cleaned_3d_points_3.xlsx`). Change the filename variable at the top of each script to switch between trials 1, 2, and 3.

## No External ML Libraries

All clustering and evaluation logic is implemented from scratch — no scikit-learn or similar libraries used.
