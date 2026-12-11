# Financial Statement Fraud Detection with Machine Learning

**MSc Thesis – Business Administration, Analytics and Information Systems, National and Kapodistrian University of Athens (NKUA)**
Author: Faidra Papavasileiou · [LinkedIn](https://www.linkedin.com/in/faidra-papavasileiou-104895323/)

> Can machine learning flag companies that manipulate their financial statements, using only publicly reported accounting data?

This project builds an **XGBoost** model that ranks US listed companies by their risk of financial statement fraud, so that auditors and regulators can focus their limited investigations on the most suspicious firms.

---

## Key results

| Metric | Result |
|---|---|
| Validation AUC (after tuning) | **0.79** (baseline 0.73) |
| Out-of-sample test AUC (2003–2008) | **0.71** |
| Fraud cases in the top 1% of flagged firms (test) | **9**, in line with published benchmarks (8–10) |

**Main findings**
- Scaling raw accounting figures by total assets improved the model more than adding classic fraud scores (Altman, Beneish).
- Handling class imbalance with a small class weight worked better than undersampling or SMOTE.
- The model finds fraud mainly in **large companies**; fraud in very small companies is much harder to detect, because their figures look "normal".
- Performance drops the further the test years are from the training period, which shows the model should be retrained regularly.

---

## Data

- About **146,000 firm-year observations** of US listed companies, 1990–2014, with 28 raw accounting variables (balance sheet and income statement) and a fraud label based on SEC enforcement actions (AAERs).
- Fraud is rare: about **0.7%** of observations, so the problem is highly imbalanced.
- Years after 2008 were excluded to avoid the effect of the financial crisis.
- The data files are not included in this repository. [Add the data source here]

## Method

1. **Data cleaning & EDA** – missing values, zero total assets, fraud rate by year and by company size.
2. **Feature engineering** – Altman Z-score and Beneish M-score components, accounting figures scaled by total assets, company size groups based on NYSE breakpoints.
3. **Time-based split** – train 1991–2001, test 2003–2008 (with a gap year), with correction for "serial fraud" so the same fraud case does not appear in both train and test.
4. **Modeling** – XGBoost; comparison of feature sets and class-imbalance techniques (class weighting, random undersampling, SMOTE).
5. **Hyperparameter tuning** – Optuna (50 trials).
6. **Evaluation** – AUC, NDCG@1%, precision and sensitivity when investigating the top 100 firms per year.
7. **Error analysis & robustness** – false positives / false negatives by company size, feature importance, sensitivity analysis with a different validation period.

## Repository structure

| Notebook | Content |
|---|---|
| `01_eda_cleaning.ipynb` | Data loading, exploratory data analysis, cleaning |
| `02_feature_engineering.ipynb` | Financial ratios (Altman, Beneish), scaling, company size |
| `03_models.ipynb` | Train/validation/test split, model variants, feature importance |
| `04_optimization.ipynb` | Class imbalance techniques, Optuna tuning |
| `05_error_analysis.ipynb` | Analysis of false negatives and false positives |
| `06_test.ipynb` | Final evaluation on the test set (2003–2008) |
| `07_sensitivity_validation.ipynb` | Sensitivity check with a different validation period |

Notebook comments are written in Greek.

## Tools

Python · pandas · NumPy · scikit-learn · XGBoost · Optuna · imbalanced-learn · SHAP · Matplotlib · Seaborn · Jupyter

## How to run

```bash
pip install -r requirements.txt
```
Place the data file `data_Fraud.csv` in the project folder and run the notebooks in order (01 → 07).

