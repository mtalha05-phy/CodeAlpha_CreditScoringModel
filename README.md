# Credit Scoring Model

CodeAlpha Machine Learning Internship, Task 1. By Muhammad Talha.

Predicts whether a loan applicant is likely to default, using income, debts, assets,
job history and past credit records. Includes a web interface.
## 🚀 Live Demo
[Launch Disease Prediction App](https://codealpha-credit-scoringmodel.streamlit.app/)
## Data
4,454 applications with a known outcome, from
https://github.com/gastonstat/CreditScoring (`CreditScoring.csv`).
The value 99999999 is treated as missing. The source's money units are not named.

## Method
- Engineered features: instalment, payment-to-income, debt-to-income, disposable
  income, loan-to-price and net worth
- Logistic Regression, Decision Tree and Random Forest compared with 5-fold CV
- 80/20 stratified split; model and cut-off chosen on training data only
- Marital status is deliberately excluded

## Test results (default is the positive class)
| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.815 | 0.759 | 0.563 | 0.641 | 0.600 |
| Decision Tree | 0.791 | 0.763 | 0.570 | 0.645 | 0.606 |
| **Random Forest** | **0.841** | **0.783** | **0.588** | **0.773** | **0.668** |

## Run (Python 3.11 or newer)
    pip install -r requirements.txt
    streamlit run app.py

`python model.py` prints the results. `python -m pytest` runs the tests.

## Currency
The data names no currency. PKR (1 unit = 1,000) and USD (1 unit = 10) are illustrative
display scales, not exchange rates.

## Limitations
Educational use only. The data is old and from one source, about 4 in 10 applicants
flagged as high risk do repay, and fairness across groups such as age was not audited.
