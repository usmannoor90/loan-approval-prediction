# Loan Approval Prediction

In this project I built a machine learning model that predicts if a loan gets approved or not.
It is a binary classification problem. The answer is only Yes or No.

I used Python, pandas, seaborn and scikit-learn.

**Best result: Logistic Regression with 87% accuracy and 0.79 F1 score on the test data.**

All the code, charts and outputs are in [`index.ipynb`](index.ipynb).

## What I did, in short

- EDA with pie chart, bar charts, histograms, box plots and a correlation heatmap
- Handled missing values with mean and most frequent value
- Encoding with Label Encoder and One Hot Encoder
- Train/test split and feature scaling with StandardScaler
- Trained 3 models: Logistic Regression, KNN and Naive Bayes
- Evaluated them with accuracy, precision, recall, F1 score and confusion matrix
- Feature engineering, then trained all 3 models again and compared
- Found and fixed a data leakage mistake

## The data

The file is [`data/loan_approval_data.csv`](data/loan_approval_data.csv).

- 1000 rows and 20 columns. The last column `Loan_Approved` is the target.
- 12 numeric columns: applicant income, coapplicant income, age, dependents, credit score, existing loans, DTI ratio, savings, collateral value, loan amount, loan term and an ID.
- 7 categorical columns: employment status, marital status, loan purpose, property area, education level, gender and employer category.
- Every column has 50 missing values (5%).
- 702 loans are rejected and 298 are approved. So around 70/30, the data is not balanced.

Anyone can use this data for practice. See the [License](#license).

## Missing values

First I separated the categorical and numerical columns.
Then I filled them with `SimpleImputer`:

- Numerical columns with the **mean**
- Categorical columns with the **most frequent** value

## EDA (Exploratory Data Analysis)

Before training anything I checked the data with charts:

- **Pie chart** of Loan_Approved, to see how balanced the classes are. 70% No and 30% Yes.
- **Bar charts** of gender and education level, to see the counts in each category.
- **Histograms with KDE** of applicant and coapplicant income, to see the distribution and check for skew.
- **Box plots** of income, loan amount, loan term, credit score, DTI ratio and savings split by approval, to check outliers and see which features separate approved from rejected.
- **Correlation heatmap** of all numeric columns, to see which features are related to Loan_Approved.

## Encoding

Models only understand numbers, so I converted the text columns:

- **Label Encoder** for `Education_Level` (it has levels: Graduate / Not Graduate) and for the target `Loan_Approved`.
- **One Hot Encoder** for employment status, marital status, loan purpose, property area, gender and employer category. These have no order, so each value gets its own column. I used `drop="first"` so there are no extra duplicate columns.

## Train/test split and scaling

- I split the data 80% train and 20% test (`random_state=42`).
- Then I used **StandardScaler** so all features are on the same scale. Income is in thousands and DTI ratio is between 0 and 1. Without scaling, KNN and Logistic Regression would give too much weight to the big numbers.
- I fitted the scaler on the train data only and then used it on the test data. So the test data stays unseen.

## Models

I trained 3 classification models:

1. **Logistic Regression**
2. **K-Nearest Neighbors (KNN)** with k = 9
3. **Gaussian Naive Bayes**

## Evaluation metrics

Accuracy alone is not enough here. The data is 70/30, so a model that always says "No" would still get 70% accuracy.
So I checked all of these:

- **Accuracy**: how many predictions are correct overall
- **Precision**: out of the loans the model approved, how many were really approved
- **Recall**: out of the loans that were really approved, how many the model found
- **F1 score**: balance between precision and recall
- **Confusion matrix**: the exact count of right and wrong predictions for each class

## Feature engineering

After the first round I tried to improve the models:

- **Credit_Score_Sq** and **DTI_Ratio_Sq**: I squared credit score and DTI ratio. These were giving the most info to the model, so I made their effect stronger.
- **Applicant_Income_log**: log of applicant income. This is used to handle skewed data and outliers. Our income data was not very skewed but I still tried it.
- I removed the original Applicant_Income, Credit_Score and DTI_Ratio columns, and also **Applicant_ID** cause it is just a row number and tells nothing about the loan.

Then I scaled again and trained all 3 models again.

## Results

Test data has 200 loans (139 rejected, 61 approved).

**Before feature engineering**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.865 | 0.783 | 0.770 | 0.777 |
| Naive Bayes | 0.865 | 0.804 | 0.738 | 0.769 |
| KNN (k=9) | 0.760 | 0.659 | 0.443 | 0.529 |

**After feature engineering**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | **0.870** | 0.778 | 0.803 | **0.790** |
| Naive Bayes | 0.865 | 0.804 | 0.738 | 0.769 |
| KNN (k=9) | 0.770 | 0.683 | 0.459 | 0.549 |

## What I learned

- **Logistic Regression is the best model here.** It found 80% of the approved loans.
- **KNN was the weakest.** It missed more than half of the approved loans (recall 0.46). KNN gives every feature the same weight when measuring distance, so the less useful columns confuse it.
- **Feature engineering helped a little.** Logistic Regression F1 went from 0.777 to 0.790 and KNN also went up a bit. Naive Bayes stayed the same. So most of the useful info was already in the original columns.
- **I made a data leakage mistake and fixed it.** After feature engineering, all my models suddenly showed 100% accuracy. I checked and found that I forgot to drop the `Loan_Approved` column from the inputs. So the model was just reading the answer. After I removed it, the scores came back to the real numbers above. Now I know that a 100% score is a red flag, not a good result.

## Run it yourself

You need [conda](https://docs.conda.io/en/latest/miniconda.html).

```bash
git clone https://github.com/usmannoor90/loan-approval-prediction.git
cd loan-approval-prediction
conda env create -f environment.yml
conda activate loan-env
```

Then open `index.ipynb` in VS Code or Jupyter, select the `loan-env` kernel and run all cells.

## What I want to do next

- Fit the imputers and encoders on the train data only. Right now they see the full data before the split, so a little info leaks.
- Use cross validation instead of only one train/test split.
- Try tree based models like Random Forest and Gradient Boosting, and try different k values for KNN.

## License

[MIT](LICENSE). Anyone can use, copy and change this project, just give credit.
