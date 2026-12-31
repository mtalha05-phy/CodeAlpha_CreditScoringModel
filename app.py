import pandas as pd
import streamlit as st
from model import HOME, JOB, predict, train

st.set_page_config(page_title="Credit Scoring", page_icon="🏦", layout="wide")


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train()


b = get_model()
st.title("Credit scoring")
st.caption("Estimates how likely an applicant is to default on a loan. "
           "An educational project, not a real lending decision.")
score_tab, perf_tab = st.tabs(["Score an applicant", "Model performance"])

with score_tab:
    st.write("Money values use the same unnamed currency units as the training data.")
    with st.form("applicant"):
        a, c, d = st.columns(3)
        a.subheader("Applicant")
        age = a.number_input("Age", 18, 70, 35)
        job = a.selectbox("Job type", list(JOB), format_func=JOB.get)
        seniority = a.number_input("Years in current job", 0, 50, 5)
        home = a.selectbox("Home", list(HOME), format_func=HOME.get, index=1)
        records = a.radio("Past bad credit records", [1, 2], horizontal=True,
                          format_func={1: "No", 2: "Yes"}.get)
        c.subheader("Finances")
        income = c.number_input("Monthly income", 1, 1000, 130)
        expenses = c.number_input("Monthly expenses", 0, 200, 55)
        assets = c.number_input("Total assets", 0, 300000, 3000, 500)
        debt = c.number_input("Existing debt", 0, 30000, 0, 100)
        d.subheader("Loan")
        amount = d.number_input("Amount requested", 100, 5000, 1000, 50)
        months = d.slider("Repayment period (months)", 6, 72, 48, 6)
        price = d.number_input("Price of the item", 100, 12000, 1400, 50)
        go = st.form_submit_button("Check credit risk", type="primary")
    if go:
        p = predict(b, dict(Seniority=seniority, Home=home, Time=months, Age=age, Records=records,
                            Job=job, Expenses=expenses, Income=income, Assets=assets,
                            Debt=debt, Amount=amount, Price=price))
        left, right = st.columns(2)
        left.metric("Probability of default", f"{p:.0%}")
        right.metric("Credit score (0 to 100, higher is safer)", round((1 - p) * 100))
        if p >= b["threshold"]:
            st.error(f"High risk. Above the {b['threshold']:.0%} cut-off, so review carefully.")
        else:
            st.success(f"Lower risk. Below the {b['threshold']:.0%} cut-off.")

with perf_tab:
    st.write(f"**{b['name']}** had the best cross-validation ROC-AUC and is used for scoring. "
             "Test results come from 20% of the data that was not used for training.")
    st.dataframe(b["table"], hide_index=True)
    left, right = st.columns(2)
    left.subheader("ROC curve")
    left.line_chart(b["roc"], x="False positive rate", y="True positive rate")
    right.subheader("Confusion matrix")
    right.dataframe(pd.DataFrame(b["confusion"], index=["Actually repaid", "Actually defaulted"],
                                 columns=["Predicted repaid", "Predicted default"]))
