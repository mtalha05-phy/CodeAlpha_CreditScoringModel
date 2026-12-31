"""Data cleaning, feature engineering, training and evaluation."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).with_name("CreditScoring.csv")
HOME = {1: "Rent", 2: "Owner", 3: "Private", 4: "Ignore", 5: "With parents", 6: "Other"}
JOB = {1: "Fixed", 2: "Part time", 3: "Freelance", 4: "Other"}
# Marital status is left out on purpose: it should not decide who gets credit.
RAW = ["Seniority", "Home", "Time", "Age", "Records", "Job", "Expenses",
       "Income", "Assets", "Debt", "Amount", "Price"]


def load_data():
    df = pd.read_csv(DATA)
    df = df[df.Status.isin([1, 2])].copy()                # drop unknown outcome
    df[["Income", "Assets", "Debt"]] = df[["Income", "Assets", "Debt"]].replace(99999999, np.nan)
    df[["Home", "Job"]] = df[["Home", "Job"]].replace(0, np.nan)
    return df[RAW], (df.Status == 2).astype(int)          # 1 = defaulted


def engineer(raw):
    x = raw.copy()
    income = x.Income.where(x.Income > 0)
    x["installment"] = x.Amount / x.Time
    x["payment_to_income"] = x.installment / income
    x["debt_to_income"] = x.Debt / income
    x["disposable_income"] = x.Income - x.Expenses
    x["loan_to_price"] = x.Amount / x.Price.where(x.Price > 0)
    x["net_worth"] = x.Assets - x.Debt
    return x


def build(estimator):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def train():
    X, y = load_data()
    X = engineer(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                        random_state=42)
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Decision tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    # Model and threshold are chosen on training data only; the test set stays unseen.
    oof = {n: cross_val_predict(build(m), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
           for n, m in candidates.items()}
    best = max(oof, key=lambda n: roc_auc_score(y_train, oof[n]))
    precision, recall, cuts = precision_recall_curve(y_train, oof[best])
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-9)
    threshold = float(cuts[f1.argmax()])

    rows, models = [], {}
    for name, est in candidates.items():
        models[name] = build(est).fit(X_train, y_train)
        p = models[name].predict_proba(X_test)[:, 1]
        pred = p >= threshold
        rows.append({"Model": name, "CV ROC-AUC": roc_auc_score(y_train, oof[name]),
                     "Test ROC-AUC": roc_auc_score(y_test, p),
                     "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred),
                     "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred)})
    p = models[best].predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    return {"model": models[best], "name": best, "threshold": threshold,
            "table": pd.DataFrame(rows).round(3),
            "roc": pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr}),
            "confusion": confusion_matrix(y_test, p >= threshold),
            "importance": pd.Series(models["Random forest"][-1].feature_importances_, index=X.columns)}


def predict(bundle, applicant):
    """applicant: dict with the RAW fields. Returns probability of default."""
    x = engineer(pd.DataFrame([applicant], columns=RAW))
    return float(bundle["model"].predict_proba(x)[0, 1])


if __name__ == "__main__":
    b = train()
    print(b["table"].to_string(index=False))
    print(f"Selected: {b['name']}, decision threshold {b['threshold']:.3f}")
    print(b["confusion"])
