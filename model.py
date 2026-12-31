import pandas as pd
import streamlit as st
from model import HOME, JOB, predict, train

st.set_page_config(page_title="Credit Scoring", page_icon="🏦", layout="wide")
st.markdown("""<style>
.block-container {max-width:1240px; padding-top:4rem}
.hero {background:#14325C; color:#fff; padding:1.4rem 1.8rem; border-radius:12px; margin-bottom:1rem}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2rem} .hero p {margin:.3rem 0 0; opacity:.85}
.score {background:#fff; border:1px solid #D9E0EA; border-top:8px solid var(--c); border-radius:12px;
        padding:1.2rem; text-align:center}
.score b {font-size:4rem; line-height:1.1; color:var(--c)}
.bar {height:10px; background:#E9EEF5; border-radius:5px; overflow:hidden}
.bar div {height:100%; width:var(--w); background:var(--c)}
.row {display:flex; justify-content:space-between; gap:1rem; padding:.55rem 0;
      border-bottom:1px solid #D9E0EA}
</style>""", unsafe_allow_html=True)

# Display amount of ONE dataset unit. An illustrative scale, not an exchange rate.
CURRENCIES = {"Pakistani rupee (PKR)": ("PKR", 1000), "US dollar (USD)": ("USD", 10),
              "Dataset units": ("units", 1)}
LABELS = {"Seniority": "Years in job", "Time": "Loan period", "Records": "Past bad records",
          "installment": "Monthly instalment", "Price": "Item price", "Amount": "Loan amount",
          "debt_to_income": "Debt to income", "disposable_income": "Disposable income",
          "loan_to_price": "Loan to price", "net_worth": "Net worth",
          "payment_to_income": "Payment to income"}


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train()


b = get_model()
st.markdown('<div class="hero"><h1>Credit risk assessment</h1><p>Enter an applicant’s details to '
            'estimate the chance of loan default. Results update as you type.</p></div>',
            unsafe_allow_html=True)
cur, scale = CURRENCIES[st.sidebar.selectbox("Currency", list(CURRENCIES))]
if scale > 1:
    st.sidebar.caption(f"The training data names no currency. For display, 1 data unit is treated "
                       f"as {cur} {scale:,}. This is an assumption, not an exchange rate.")
st.sidebar.info("Educational project. Do not use it for real lending decisions.")


def money(box, label, low, high, default, step):
    value = box.number_input(f"{label} ({cur})", low * scale, high * scale, default * scale,
                             step * scale, key=f"{cur}-{label}")
    box.caption(f"{cur} {value:,}")
    return value


score_tab, perf_tab = st.tabs(["Assess an applicant", "Model performance"])

with score_tab:
    form, result = st.columns([2, 1], gap="large")
    with form:
        with st.container(border=True):
            st.subheader("Applicant")
            a, c = st.columns(2)
            age = a.number_input("Age (years)", 18, 70, 35)
            job = c.selectbox("Job type", list(JOB), format_func=JOB.get)
            seniority = a.number_input("Years in current job", 0, 50, 5)
            home = c.selectbox("Housing", list(HOME), format_func=HOME.get, index=1)
            records = st.radio("Past bad credit records", [1, 2], horizontal=True,
                               format_func={1: "No", 2: "Yes"}.get)
        with st.container(border=True):
            st.subheader("Finances")
            a, c = st.columns(2)
            income = money(a, "Monthly income", 1, 1000, 130, 5)
            expenses = money(c, "Monthly expenses", 0, 200, 55, 5)
            assets = money(a, "Total assets", 0, 300000, 3000, 500)
            debt = money(c, "Existing debt", 0, 30000, 0, 100)
        with st.container(border=True):
            st.subheader("Loan request")
            a, c = st.columns(2)
            amount = money(a, "Loan amount", 100, 5000, 1000, 50)
            price = money(c, "Item price", 100, 12000, 1400, 50)
            months = st.slider("Repayment period (months)", 6, 72, 48, 6)

    applicant = dict(Seniority=seniority, Home=home, Time=months, Age=age, Records=records, Job=job,
                     Expenses=expenses / scale, Income=income / scale, Assets=assets / scale,
                     Debt=debt / scale, Amount=amount / scale, Price=price / scale)
    p = predict(b, applicant)
    high = p >= b["threshold"]
    colour, verdict = ("#B3261E", "High risk") if high else ("#1B7A43", "Lower risk")
    score = round((1 - p) * 100)
    instalment, spare = amount / months, income - expenses
    with result:
        st.markdown(f'<div class="score" style="--c:{colour};--w:{score}%">Credit score<br>'
                    f'<b>{score}</b> / 100<div class="bar"><div></div></div>'
                    f'<h3 style="color:{colour}">{verdict}</h3>Probability of default: {p:.0%}<br>'
                    f'<small>High-risk cut-off: {b["threshold"]:.0%}</small></div>',
                    unsafe_allow_html=True)
        summary = pd.DataFrame({"Measure": ["Monthly instalment, before interest",
                                            "Income left after expenses",
                                            "Instalment as share of income", "Debt to monthly income"],
                                "Value": [f"{cur} {instalment:,.0f}", f"{cur} {spare:,.0f}",
                                          f"{instalment / income:.0%}", f"{debt / income:.1f}×"]})
        rows = "".join(f'<div class="row"><span>{m}</span><strong>{v}</strong></div>'
                       for m, v in summary.values)
        st.markdown(rows, unsafe_allow_html=True)
        if instalment > spare:
            st.warning("The instalment is more than the income left after expenses.")
        report = (f"Credit score: {score}/100\nVerdict: {verdict}\nDefault probability: {p:.0%}\n"
                  + "\n".join(f"{m}: {v}" for m, v in summary.values))
        st.download_button("Download report", report, "credit_report.txt")

with perf_tab:
    best = b["table"].set_index("Model").loc[b["name"]]
    st.subheader(f"{b['name']} is used for scoring")
    for box, name in zip(st.columns(4), ["Test ROC-AUC", "Accuracy", "Precision", "Recall"]):
        box.metric(name, f"{best[name]:.3f}", border=True)
    st.caption("Measured on 20% of the data that was not used for training.")
    st.dataframe(b["table"], hide_index=True)
    left, right = st.columns(2)
    left.subheader("ROC curve")
    left.line_chart(b["roc"], x="False positive rate", y="True positive rate")
    right.subheader("What the Random forest relies on")
    importance = pd.Series(b["model"][-1].feature_importances_, index=b["model"].feature_names_in_)
    right.bar_chart(importance.rename(index=LABELS), horizontal=True, x_label="Importance")
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(b["confusion"], index=["Actually repaid", "Actually defaulted"],
                              columns=["Predicted repaid", "Predicted default"]))
