# AI4I 2020 Predictive Maintenance: Industrial Engineering EDA & Leak-Free ML

Industrial Engineering Exploratory Data Analysis (EDA) and leak-free imbalanced classification pipeline on the **AI4I 2020 Predictive Maintenance Dataset** (10,000 machine operating cycles, 3.39% failure rate / 339 total failures).

## Problem & Dataset
- **Dataset**: AI4I 2020 Predictive Maintenance Dataset (`10,000` cycles, `14` columns, `0` missing values, `0` duplicates)
- **Target**: `Machine failure` (`339` failures, `3.39%` positive class)
- **Failure Modes**: `HDF` (115), `OSF` (98), `PWF` (95), `TWF` (46), `RNF` (19)

## Key Industrial Engineering Findings
- **Preventive Maintenance Threshold (Tool Wear)**: Failure rate remains steady at `2.07%–2.52%` up to `180 min`, then jumps >4x to **`9.18%`** in the `181–253 min` bin. Replacing/inspecting tools around `170–180 min` targets wear-driven downtime.
- **Thermal Cooling Control (Process - Air Temp Diff)**: Cycles with `<= 8.6K` temperature differential exhibit a **`17.50%`** failure rate and account for **all `115` Heat Dissipation Failures (`HDF`)** (`HDF = 0` above `8.6K`).
- **Quality Segment & Load Management (`Type L`)**: Low-quality (`L`) products have the highest failure rate (**`3.92%`** vs `2.77%` `M` and `2.09%` `H`), heavily driven by Overstrain Failures (`OSF = 87`).

## Leak-Free ML Results (80/20 Stratified Split, n = 2,000 Test)
All leaky columns (`UDI`, `Product ID`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded from `X`, using only physical/process measurements, `Type`, and engineered features (`Temp_diff`, `Power_W`, `Overstrain`).

| Model | PR-AUC | ROC-AUC | Recall | Precision | F1-Score |
|---|---:|---:|---:|---:|---:|
| **LightGBM** | **0.9008** | **0.9822** | **0.8382** | **0.9048** | **0.8702** |
| Random Forest | 0.8717 | 0.9781 | — | — | — |
| Logistic Regression | 0.4336 | 0.9045 | — | — | — |

## Live Kaggle Notebook
- [IE EDA: Manufacturing Quality & Failure Analysis](https://www.kaggle.com/code/sarpbasdemir/ie-eda-manufacturing-quality-failure-analysis)
