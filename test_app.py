from streamlit.testing.v1 import AppTest
from model import load_data, predict, train

SAFE = dict(Seniority=15, Home=2, Time=24, Age=45, Records=1, Job=1, Expenses=45,
            Income=250, Assets=10000, Debt=0, Amount=500, Price=1200)
RISKY = dict(Seniority=0, Home=1, Time=60, Age=22, Records=2, Job=2, Expenses=70,
             Income=60, Assets=0, Debt=2000, Amount=2000, Price=2000)


def test_data():
    X, y = load_data()
    assert len(X) == len(y) > 4000 and set(y) == {0, 1}
    assert X.Income.max() < 99999999


def test_model_quality_and_sense():
    b = train()
    assert b["table"]["Test ROC-AUC"].max() > 0.75
    assert 0 <= predict(b, SAFE) < b["threshold"] < predict(b, RISKY) <= 1


def test_app_scores_an_applicant():
    app = AppTest.from_file("app.py", default_timeout=120).run()
    assert not app.exception
    app.radio[0].set_value(2).run()
    assert not app.exception and len(app.metric) == 4
