# Loan Approval Prediction

Predicting whether a loan application is approved, using applicant income, credit score, debt-to-income ratio and other details. It's a binary classification project built with pandas and scikit-learn.

**Best model: Logistic Regression, 87% accuracy and 0.79 F1 on held-out test data.**

The full analysis, with code, charts and results, is in [`index.ipynb`](index.ipynb).

## The data

[`data/loan_approval_data.csv`](data/loan_approval_data.csv) has 1,000 loan applications with 19 input columns and the target, `Loan_Approved` (Yes/No).

- **Numeric (12):** applicant and co-applicant income, age, dependents, credit score, existing loans, DTI ratio, savings, collateral value, loan amount, loan term, and an ID column.
- **Categorical (7):** employment status, marital status, loan purpose, property area, education level, gender, employer category.
- **Missing values:** every column has 50 missing values (5%).
- **Class balance:** 702 rejected and 298 approved, roughly 70/30. Accuracy alone overstates performance on data like this, so precision, recall and F1 are reported too.

You're free to use the CSV for your own practice; see [License](#license).

## Approach

1. **Cleaning:** filled missing numeric values with the column mean and missing categorical values with the most frequent value (`SimpleImputer`).
2. **Exploratory analysis:** class balance (pie chart), category counts (bar charts), income distributions (histograms), outliers by approval status (box plots), and a correlation heatmap.
3. **Encoding:** label encoding for the ordinal `Education_Level` and the target; one-hot encoding (`drop="first"`) for the 6 nominal columns.
4. **Split and scale:** 80/20 train/test split (`random_state=42`), then `StandardScaler` fitted on the training set only.
5. **Models:** Logistic Regression, K-Nearest Neighbors (k=9) and Gaussian Naive Bayes.
6. **Feature engineering:** added squared credit score, squared DTI ratio and log income, and dropped the ID column, then retrained all three models.

## Results

Test set: 200 applications (139 rejected, 61 approved).

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | **0.870** | 0.778 | 0.803 | **0.790** |
| Naive Bayes | 0.865 | 0.804 | 0.738 | 0.769 |
| KNN (k=9) | 0.770 | 0.683 | 0.459 | 0.549 |

*These scores are after feature engineering. Before it, the scores were: Logistic Regression 0.865 accuracy / 0.777 F1, Naive Bayes 0.865 / 0.769, KNN 0.760 / 0.529.*

**What the results show**
- **Logistic Regression** is the best overall model. It finds 80% of the approved applicants.
- **KNN** misses more than half of the approved applicants (recall 0.46). It treats all 28 features as equally important when measuring distance, so the uninformative columns drown out the useful ones.
- **Feature engineering** gave small gains (Logistic Regression F1 rose from 0.777 to 0.790). Most of the signal was already in the original columns.
- **Target leakage:** while I was building the engineered feature set, every model briefly scored 100%. The target column had been left in the inputs. Removing it brought the scores back to the realistic numbers above. A perfect score is a warning sign, not a result.

## Run it yourself

You need [conda](https://docs.conda.io/en/latest/miniconda.html).

```bash
git clone https://github.com/usmannoor90/loan-approval-prediction.git
cd loan-approval-prediction
conda env create -f environment.yml
conda activate loan-env
```

Then open `index.ipynb` in VS Code or Jupyter, select the `loan-env` kernel, and run all cells.

## Next steps

- Fit the imputers and encoders on the training split only. They currently see the whole dataset before the split, which leaks a little information.
- Use cross-validation instead of a single train/test split.
- Try tree-based models (Random Forest, Gradient Boosting) and tune KNN's `k`.

## License

[MIT](LICENSE): free to use, copy and adapt, with attribution.
