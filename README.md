# Feature Scaling and K-NN — Machine Learning I

*[Ler em Português](README.pt-br.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/ML_Atividade_05_Escalonamento_e_KNN/blob/main/atividade_pratica_ml_semana5_colab.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

This repository contains the practical solution for **Week 5 Assignment — Machine Learning I**, focused on an in-depth study of the impact of **Feature Scaling** (`MinMaxScaler` vs. `StandardScaler`), **Decision Tree Invariance**, **Sensitivity to Outliers**, **Data Leakage Prevention**, and **Hyperparameter $k$ Tuning in K-NN** using the *Breast Cancer Wisconsin* dataset.

---

## Academic Information

* **Program:** Data Science
* **Course:** Machine Learning I
* **Professor:** Prof. Me. Mateus Guilherme Fuini
* **Student:** Rodolfo Vinicius Cima Takemoto

---

## Assignment Objectives and Workflow

1. **Load and Explore the Dataset:** Import *Breast Cancer Wisconsin* (`load_breast_cancer`), inspect the binary target distribution, and identify features with disparate scales.
2. **Stratified Split (80/20):** Split the dataset preserving class proportions via `stratify=y`, keeping the test set strictly isolated to prevent *Data Leakage*.
3. **Unscaled Baseline:** Train a `KNeighborsClassifier(n_neighbors=5)` on raw features and record Accuracy, Precision, Recall, and F1-Score.
4. **Min-Max Normalization:** Fit `MinMaxScaler` on training data and transform train/test splits, comparing against the baseline.
5. **Z-Score Standardization:** Fit `StandardScaler` on training data and evaluate K-NN.
6. **Geometric Impact Analysis:** Visually compare feature transformations (2D scatter plots) and explain why distance-based metrics change.
7. **Comparison with Decision Tree:** Demonstrate the invariance of orthogonal-split, rank-based models to feature scaling (`np.array_equal == True`).
8. **Data Leakage Investigation:** Deliberately apply incorrect scaling to the full dataset before splitting and contrast it with proper leakage-free preprocessing.
9. **Outlier Impact:** Inject a synthetic extreme outlier and compare compression effects in `MinMaxScaler` vs. distortion in `StandardScaler`.
10. **Hyperparameter $k$ Tuning:** Sweep $k \in \{1, 3, 5, 7, 9, 11, 15\}$, plot complexity curves, and diagnose the bias–variance trade-off.

---

## Comparative Model Summary

| Configuration / Algorithm | Accuracy | Precision | Recall | F1-Score | Status / Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **K-NN ($k=5$) Unscaled (Baseline)** | `0.9123` | `0.9429` | `0.9167` | `0.9296` | Distorted by large-magnitude features |
| **K-NN ($k=5$) + MinMaxScaler** | `0.9825` | `0.9730` | `1.0000` | `0.9863` | +5.67 p.p. jump in F1-score |
| **K-NN ($k=5$) + StandardScaler** | `0.9561` | `0.9589` | `0.9722` | `0.9655` | Balanced performance with Z-score |
| **Decision Tree (Unscaled)** | `0.9123` | `0.9559` | `0.9028` | `0.9286` | Orthogonal-partition baseline |
| **Decision Tree (MinMax / Standard)** | `0.9123` | `0.9559` | `0.9028` | `0.9286` | 100% identical predictions (Invariant) |
| **Optimized K-NN ($k=3$ + StandardScaler)** | **`0.9825`** | **`0.9730`** | **`1.0000`** | **`0.9863`** | **Best model (Highest Test F1 & Minimal Gap)** |

---

## Tools Used

In accordance with academic transparency guidelines:

* **Development Environment:** Google Colaboratory / Antigravity IDE (Python 3.11 / Jupyter Kernel).
* **Core Libraries:** `scikit-learn` (modeling and metrics), `pandas` & `numpy` (data manipulation), `matplotlib` & `seaborn` (visualization).
* **AI Assistance (Antigravity / Gemini):** Support in structuring the experimental pipeline, formatting technical reports, and automating version control via GitHub MCP.

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/aj1no/ML_Atividade_05_Escalonamento_e_KNN.git
   cd ML_Atividade_05_Escalonamento_e_KNN
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # or
   .\venv\Scripts\activate  # Windows
   ```

3. Install dependencies:
   ```bash
   pip install scikit-learn pandas numpy matplotlib seaborn jupyter
   ```

4. Launch Jupyter Notebook or open in Google Colab:
   ```bash
   jupyter notebook atividade_pratica_ml_semana5_colab.ipynb
   ```

---

## License

This project is licensed under the [MIT License](LICENSE).
