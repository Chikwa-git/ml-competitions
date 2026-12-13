# Machine Learning Competitions

Notebooks from machine learning competitions I took part in while studying ML. Each folder has the full notebook, from data exploration to the submission file, with the results it recorded.

| Competition | Platform | Problem | Recorded result |
|---|---|---|---|
| [Loan Prediction](loan-prediction-analytics-vidhya/) | Analytics Vidhya | Binary classification: will a home loan be approved? | 0.798 accuracy in 5-fold CV · 0.854 on a 20% hold-out |
| [Spaceship Titanic](spaceship-titanic/) | Kaggle | Binary classification: was a passenger transported? | 0.815 accuracy in 5-fold CV |

## Loan Prediction (Analytics Vidhya)

**Problem.** Predict `Loan_Status` (approved or not) from applicant data: income, loan amount and term, credit history, property area, marital status and education. 614 labeled rows; the test set has 367.

**Approach**

1. **Exploration.** Approval rates by category, boxplots and correlations. Credit history is by far the strongest signal (79% approval vs 9%); property area comes next. Engineered features (total income, log income, EMI, balance income, loan-to-income ratio) showed no extra signal, so they were left out.
2. **Leak-free preprocessing.** Stratified 80/20 split first; imputation and encoding live inside a scikit-learn `ColumnTransformer` pipeline fitted only on training folds. Missing credit history is kept as its own category, because that group's approval rate (70%) matches neither existing value.
3. **Model comparison.** Logistic Regression, Random Forest and XGBoost with stratified 5-fold cross-validation.
4. **Tuning and overfitting check.** `RandomizedSearchCV` for Random Forest and XGBoost. The first tuned Random Forest scored 0.876 on train vs 0.794 in CV, so the search space was narrowed (shallower trees, larger leaves) until train and CV matched (0.798 / 0.798).
5. **A finding worth checking.** The tuned Random Forest and XGBoost reached exactly the same score. Comparing out-of-fold predictions showed both models made identical predictions on all 491 training rows (probability correlation 0.98): with these features, both collapse to essentially the credit history rule.
6. **Decision threshold.** Precision/recall analysis on the hold-out set. Raising the threshold from 0.5 to 0.65 lifts recall of rejected loans from 0.55 to 0.63 with the same 0.85 accuracy, which suits a lender that wants to catch more bad loans.
7. **Submission.** Final predictions on `test.csv` with the 0.65 threshold.

**Results recorded in the notebook**

| Metric | Value |
|---|---|
| Random Forest, 5-fold CV accuracy (tuned) | 0.798 |
| Random Forest, hold-out accuracy (123 rows) | 0.854 |
| Rejected-loan recall on hold-out, threshold 0.5 → 0.65 | 0.55 → 0.63 |

The public leaderboard score is not saved in the notebook, so it is not listed here.

**Stack:** Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn (Google Colab).

**Run it:** download `train.csv` and `test.csv` from the Analytics Vidhya Loan Prediction practice problem, put them next to the notebook and run all cells. The data is not included in this repository.

## Spaceship Titanic (Kaggle)

**Problem.** Predict `Transported` (true or false) from passenger data: home planet, cryosleep, cabin, destination, age, VIP status and spending on board.

**Notebooks**

- [`feature_engineering.ipynb`](spaceship-titanic/feature_engineering.ipynb): the exploration stage (missing values, cabin and group analysis, mutual information scores) that led to the final notebook.
- [`spaceship-titanic.ipynb`](spaceship-titanic/spaceship-titanic.ipynb): the final notebook. The approach and results below refer to it.

**Approach**

1. **Feature engineering.** `PassengerId` and `Cabin` are split into parts (passenger number in the group; cabin deck, number, side and region), spending is aggregated into totals and a ratio, and `Name` is dropped.
2. **Preprocessing.** Ordinal and one-hot encoding in a scikit-learn `ColumnTransformer` inside the model pipeline; missing categories in the one-hot columns get their own value.
3. **Model.** XGBoost with stratified 5-fold cross-validation.
4. **Tuning.** `RandomizedSearchCV` with 50 iterations.
5. **Model inspection.** SHAP plots and calibration curves, including an isotonic calibration comparison.
6. **Submission.** Predictions on `test.csv` from the best model found by the search.

**Results recorded in the notebook**

| Metric | Value |
|---|---|
| XGBoost, 5-fold CV accuracy before the search | 0.8125 |
| XGBoost, best 5-fold CV accuracy with `RandomizedSearchCV` (50 iterations) | 0.8153 |

The public leaderboard score is not saved in the notebook, so it is not listed here.

**Stack:** Python, pandas, scikit-learn, XGBoost, SciPy, SHAP, matplotlib.

**Run it:** download `train.csv` and `test.csv` from the Spaceship Titanic competition page on Kaggle, put them in a `spaceship-titanic/` subfolder next to the notebooks and run all cells. The data is not included in this repository.

---

**Lincoln Okoti Neves** · [LinkedIn](https://www.linkedin.com/in/lincoln-okoti) · [GitHub](https://github.com/Chikwa-git)
