# Diamond Cut Classification (Supervised Learning)

This project builds an end-to-end supervised learning pipeline to **predict diamond cut quality**
(5 classes: *Ideal, Premium, Very Good, Good, Fair*) from tabular attributes:
**carat, color, clarity, depth, table, price**.

It includes **data cleaning**, **EDA**, **stratified train/val/test splitting**, **model training & tuning**,
**overfitting control**, a **performance dashboard**, and a **risk-based evaluation** that penalizes
costly misclassifications and over-confident predictions.

---

## 📂 Project Structure

```
diamonds_cut_project/
├── classification.py
├── classification_analysis.py
├── feature_engineering.py
├── hyperparameter_tuning.py
├── main.py
├── overfitting_handling.py
├── performance_analysis.py
├── pdf_saver.py
├── risk_function.py
├── Diamonds Prices2022.csv           # dataset (place here)
└── figures_pdf/                      # auto-generated
    ├── fig1.pdf   # feature distributions (EDA)
    ├── fig2.pdf   # correlation heatmap (EDA)
    ├── fig3.pdf   # model comparison & selection
    ├── fig4.pdf   # performance dashboard (metrics/time/AUC/importance/curve)
    ├── fig5.pdf   # overfitting & regularization analysis
    └── fig6.pdf   # risk-function analysis
```

---

## 📊 Methods Overview

### Preprocessing & EDA

* Ordinal encoding for **cut, color, clarity**.
* Keep positive numeric values only; drop unreasonable rows.
* Outlier removal with **Z-Score** (|z| > 3) and **IQR** (±1.5×IQR).
* EDA:

  * `fig1.pdf`: feature distributions with stats.
  * `fig2.pdf`: full Pearson correlation matrix.

### Data Splitting & Scaling

* **Stratified split**: 70% train, 10% val, 20% test.
* **StandardScaler** fit on train only, applied to val/test.
* Validation is used for **early stopping** (MLP) and as **eval\_set** for XGBoost.

### Models

* **Decision Tree**, **Random Forest**, **MLP**, **XGBoost**.
* Unified training in `classification.py`; optional val set when supported.

### Hyperparameter Tuning

* `GridSearchCV` (3-fold) per model in `hyperparameter_tuning.py`.
* Searches depth/regularization/learning-rate/ensemble-size as relevant.

### Evaluation & Selection

* Metrics: **Accuracy, Precision, Recall, Macro-F1, multiclass AUC**.
* `fig3.pdf`: model comparison and selection summary.
* `fig4.pdf`: dashboard — metrics, training time, AUC, feature importance (XGBoost), learning curve.

### Overfitting & Regularization

* `fig5.pdf`: deep vs. shallow tree; MLP with/without early stopping.
* Learning curves + train–test gap ("overfitting score") + test accuracy comparison.

### Risk-Based Evaluation

* Composite **risk function**:

  * 0–1 error (40%)
  * **Cost-sensitive** misclassification (50%) — heavier penalty for downgrading premium cuts
  * **Confidence penalty** (10%) — entropy-based
* `fig6.pdf`: total risk, component breakdown, risk–performance trade-off, ranking.

---

## 🛠️ Setup

### 1) (Optional) Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2) Install dependencies

If you have `requirements.txt`, run:

```bash
pip install -r requirements.txt
```

Otherwise:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost reportlab pypdf
```

### 3) Dataset

Place `Diamonds Prices2022.csv` in the project root (same folder as `main.py`).

---

## ▶️ How to Run

Run the full pipeline:

```bash
python main.py
```

This will:

* Preprocess data and generate EDA (`fig1.pdf`, `fig2.pdf`)
* Tune **Decision Tree / Random Forest / MLP / XGBoost** with GridSearchCV
* Compare models and select the best (`fig3.pdf`)
* Produce a performance dashboard (`fig4.pdf`)
* Analyze overfitting & regularization (`fig5.pdf`)
* Evaluate with the composite risk function and rank models (`fig6.pdf`)

All outputs are saved under `figures_pdf/`.

---

## 📁 Outputs

* `fig1.pdf` — Feature distributions (EDA)
* `fig2.pdf` — Correlation heatmap (EDA)
* `fig3.pdf` — Model comparison & selection (incl. F1 on test)
* `fig4.pdf` — Metrics, training time, multiclass AUC, XGBoost importance, learning curve
* `fig5.pdf` — Overfitting analysis (learning curves, gap scores, test accuracy)
* `fig6.pdf` — Risk analysis (total risk, components, trade-off, final ranking)
* `diamonds_clean_numeric.csv` — Cleaned dataset saved by the pipeline

---

## ✅ Key Results (current run)

* **Best Overall Model:** **XGBoost**

  * Accuracy: **0.746**
  * Macro-F1: **0.730**
  * Avg. AUC: **0.914**
  * Train time: \~**5.52s**
* **Best by Risk Function:** **XGBoost**

  * Total Risk: **0.161**
  * Components (unweighted): error=0.254, weighted cost=0.538, confidence penalty=0.653
* **Overfitting Control:**

  * Shallow Tree: Test ≈ **0.729**, Gap ≈ **0.005** (good)
  * MLP + Early Stopping: Gap ≈ **0.013**
  * MLP (no ES): Gap ≈ **0.032** (moderate)
  * Deep Tree: Gap ≈ **0.348** (high overfitting)

---

## 🔍 Reproducibility

* `random_state=42` where applicable
* **Stratified** splits for class balance
* **Scaling** fits on train only (transform val/test)

---

## 🧩 Files — What They Do

* `feature_engineering.py` — loading, cleaning, ordinal encoding, outlier removal, EDA plots, stratified split, scaling
* `classification.py` — training wrappers for DT/RF/MLP/XGB (with optional val)
* `hyperparameter_tuning.py` — GridSearchCV spaces & best estimators
* `classification_analysis.py` — model comparison plots / summaries
* `performance_analysis.py` — dashboard: metrics/time/AUC/importance/curve
* `overfitting_handling.py` — learning curves, train–test gap, regularization
* `risk_function.py` — composite risk computation & visualization
* `pdf_saver.py` — helpers for saving figures as PDFs
* `main.py` — orchestrates the whole pipeline (end-to-end)

---

## 🧪 Extend the Project

* Add new models or richer hyperparameter grids
* Adjust the **cost matrix** in `risk_function.py` to match business needs
* Add domain features (ratios/interactions) in `feature_engineering.py`
* Export trained model + scaler for deployment

---

## 🔗 Data & Code

* Dataset: Kaggle “Diamonds” (place your local CSV as `Diamonds Prices2022.csv`)
* This repository includes all scripts to reproduce the analysis and figures

---

## 👩‍💻 Author

* Roni Shine Zilberberg

---

## 📬 Contact

Questions or feedback: **[ronishzil@gmail.com](mailto:ronishzil@gmail.com)**

---

## 📄 License

Academic / coursework use. For other uses, please contact the author(s).

---

**Tip:** If you change the dataset name or path, update the input in `main.py`. The pipeline prints a clear step-by-step log and saves all figures into `figures_pdf/` automatically.
