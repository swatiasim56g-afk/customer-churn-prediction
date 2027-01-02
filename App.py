from pathlib import Path

import joblib, numpy as np, pandas as pd, streamlit as st

import plotly.express as px, plotly.graph_objects as go
..
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve

st.set_page_config(page_title="ChurnScope", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"] {background:#fff; border-right:1px solid #e5e7eb;}
[data-testid="stMetric"] {background:#fff; border-radius:10px;}
.insight {background:#edf1fc; border:1px solid #cdd7f3; border-radius:10px; padding:14px 18px; margin:8px 0 16px; color:#1f2937;}
</style>""", unsafe_allow_html=True)
HERE = Path(__file__).parent

@st.cache_resource
def load_model():
    return joblib.load(HERE / "churn_model.joblib")

if not (HERE / "churn_model.joblib").exists():
    st.error("churn_model.joblib not found. Keep it in the same folder as app.py.")
    st.stop()
art = load_model()
model, features = art["model"], art["features"]

def score(frame):
    return model.predict_proba(frame[features])[:, 1]

def download(frame, name, label="Export CSV"):
    st.download_button(label, frame.to_csv(index=False), name, "text/csv")

@st.cache_data
def load_data():
    d = pd.read_csv(HERE / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    d["TotalCharges"] = pd.to_numeric(d.TotalCharges, errors="coerce").fillna(0)
    p = score(d)
    t = art["threshold"]
    d["Probability"] = p
    d["Health"] = np.round((1 - p) * 100).astype(int)
    d["Risk"] = np.select([p >= t, p >= t / 2], ["High", "Medium"], "Low")
    d["Tier"] = np.select([d.MonthlyCharges >= 80, d.MonthlyCharges >= 50], ["Premium", "Standard"], "Basic")
    extras = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    low_use = d[extras].eq("Yes").sum(axis=1) <= 1
    d["Signals"] = [[n for n, on in (("Churn risk", a), ("Few add-ons", b), ("Month-to-month", c)) if on]
                    for a, b, c in zip(p >= t, low_use, d.Contract.eq("Month-to-month"))]
    return d

df = load_data()
st.sidebar.title("ChurnScope")
page = st.sidebar.radio("Menu", ["Segmentation", "Predict a customer", "Batch scoring", "Model performance"])

if page == "Segmentation":
    title, action = st.columns([4, 1])
    title.title("Customer segmentation")
    title.caption("Analyze customers by health, value and churn risk")
    summarize = action.button("Summarize key trends", type="primary")

    f1, f2, f3, f4 = st.columns(4)
    status = f1.selectbox("Status", ["Current customers", "All customers", "Churned customers"])
    view = df if status == "All customers" else df[df.Churn == ("No" if status.startswith("Current") else "Yes")]
    for box, col, label in [(f2, "Contract", "Contract"), (f3, "InternetService", "Internet"), (f4, "PaymentMethod", "Payment")]:
        choice = box.selectbox(label, ["All"] + sorted(df[col].unique()))
        if choice != "All":
            view = view[view[col] == choice]
    if view.empty:
        st.warning("No customers match these filters. Change a filter above.")
        st.stop()

    risky = view[view.Risk == "High"]
    worst = view.groupby("Contract").Probability.mean()
    text = (f"{len(risky):,} of {len(view):,} customers are high risk, paying "
            f"${risky.MonthlyCharges.sum():,.0f} a month. {worst.idxmax()} contracts have the "
            f"highest average churn probability ({worst.max():.0%}).")
    st.markdown(f'<div class="insight"><b>Key insight</b><br>{text}</div>', unsafe_allow_html=True)
    if summarize:
        for col in ["InternetService", "PaymentMethod", "Tier"]:
            g = view.groupby(col).Probability.mean()
            st.write(f"- {col}: highest risk is **{g.idxmax()}** ({g.max():.0%}), lowest is **{g.idxmin()}** ({g.min():.0%}).")

    for box, (label, value) in zip(st.columns(5), [
            ("Customers", f"{len(view):,}"), ("Monthly revenue", f"${view.MonthlyCharges.sum() / 1000:,.1f}K"),
            ("Avg health score", f"{view.Health.mean():.0f}"), ("High risk share", f"{len(risky) / len(view):.1%}"),
            ("Revenue at risk", f"${risky.MonthlyCharges.sum() / 1000:,.1f}K")]):
        box.metric(label, value, border=True)

    table_tab, viz_tab, cohort_tab, action_tab = st.tabs(["Customer table", "Visualizations", "Cohort analysis", "Actions"])
    with table_tab:
        a, b, c, d = st.columns(4)
        search = a.text_input("Search customer ID")
        tier = b.selectbox("Tier", ["All", "Premium", "Standard", "Basic"])
        risk = c.selectbox("Risk level", ["All", "High", "Medium", "Low"])
        signal = d.selectbox("Signal", ["All", "Churn risk", "Few add-ons", "Month-to-month"])
        t = view[view.customerID.str.contains(search.strip(), case=False, regex=False)]
        if tier != "All": t = t[t.Tier == tier]
        if risk != "All": t = t[t.Risk == risk]
        if signal != "All": t = t[t.Signals.apply(lambda s: signal in s)]
        t = t.sort_values("MonthlyCharges", ascending=False)
        t = t[["customerID", "Tier", "MonthlyCharges", "Health", "Risk", "tenure", "Contract", "Signals"]]
        st.subheader(f"Customer segments ({len(t):,} accounts)")
        color = lambda h: f"color:{'#dc2626' if h < 50 else '#16a34a' if h >= 70 else '#d97706'}; font-weight:600"
        st.dataframe(t.head(500).style.map(color, subset=["Health"]).format({"MonthlyCharges": "${:.2f}"}),
                     hide_index=True, column_config={"Signals": st.column_config.ListColumn()})
        st.caption("Shows up to 500 rows. The export includes all matching rows.")
        download(t.assign(Signals=t.Signals.str.join(", ")), "segment.csv", "Export this segment")
    with viz_tab:
        l, r = st.columns(2)
        colors = {"High": "#dc2626", "Medium": "#f59e0b", "Low": "#16a34a"}
        l.plotly_chart(px.pie(view, names="Risk", hole=.6, color="Risk", color_discrete_map=colors, title="Risk mix"))
        r.plotly_chart(px.histogram(view, x="Health", nbins=20, title="Health score spread"))
        st.plotly_chart(px.scatter(view, x="tenure", y="MonthlyCharges", color="Risk", color_discrete_map=colors,
                                   opacity=.5, title="Tenure and monthly charges by risk"))
    with cohort_tab:
        bins = pd.cut(df.tenure, [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
        pivot = df.assign(Group=bins, Left=df.Churn.eq("Yes")).pivot_table(
            index="Group", columns="Contract", values="Left", aggfunc="mean", observed=False)
        st.plotly_chart(px.imshow(pivot, text_auto=".0%", color_continuous_scale="Blues",
                                  title="Actual churn rate by tenure (months) and contract, all customers"))
    with action_tab:
        st.write("Suggested follow-ups to test. The data does not prove they will reduce churn.")
        st.markdown("- Offer month-to-month high-risk customers a one-year plan.\n"
                    "- Call new high-value customers during their first year.\n"
                    "- Offer add-ons such as tech support to customers with few of them.")

elif page == "Model performance":
    st.write(f"Selected model: **{art['name']}**")
    st.subheader("Cross-validation comparison")
    st.dataframe(art["cv"].round(3))
    t = st.slider("Decision threshold", 0.05, 0.90, round(art["threshold"], 2), 0.01,
                  help="Lower values catch more churners but raise more false alarms.")
    y, p = art["y_test"], art["proba"]
    pred = (p >= t).astype(int)
    for box, (label, value) in zip(st.columns(3), [
            ("ROC AUC (test)", roc_auc_score(y, p)),
            ("Precision", precision_score(y, pred, zero_division=0)), ("Recall", recall_score(y, pred))]):
        box.metric(label, f"{value:.3f}", border=True)
    left, right = st.columns(2)
    names = ["Stayed", "Churned"]
    left.plotly_chart(px.imshow(confusion_matrix(y, pred), x=names, y=names, text_auto=True,
                                color_continuous_scale="Teal", title="Confusion matrix",
                                labels=dict(x="Predicted", y="Actual")))
    fpr, tpr, _ = roc_curve(y, p)
    fig = go.Figure([go.Scatter(x=fpr, y=tpr, name="Model"),
                     go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash"))])
    right.plotly_chart(fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                                         yaxis_title="True positive rate"))
    imp = art["importance"].tail(10)
    st.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h", title="Most influential features",
                           labels={"x": "Drop in ROC AUC", "y": ""}, color_discrete_sequence=["#0F6E6E"]))

elif page == "Predict a customer":
    left, mid, right = st.columns(3)
    def pick(box, label, col):
        return box.selectbox(label, sorted(df[col].unique()))
    row = {"gender": pick(left, "Gender", "gender"),
           "SeniorCitizen": int(left.toggle("Senior citizen")),
           "Partner": pick(left, "Partner", "Partner"),
           "Dependents": pick(left, "Dependents", "Dependents"),
           "tenure": left.number_input("Tenure (months)", 0, 72, 12),
           "Contract": pick(mid, "Contract", "Contract"),
           "PaperlessBilling": pick(mid, "Paperless billing", "PaperlessBilling"),
           "PaymentMethod": pick(mid, "Payment method", "PaymentMethod"),
           "MonthlyCharges": mid.number_input("Monthly charges ($)", 0.0, 200.0, 70.0)}
    row["TotalCharges"] = mid.number_input("Total charges ($)", 0.0, 10000.0,
                                           float(row["tenure"] * row["MonthlyCharges"]))
    row["PhoneService"] = pick(right, "Phone service", "PhoneService")
    row["MultipleLines"] = (right.selectbox("Multiple lines", ["No", "Yes"])
                            if row["PhoneService"] == "Yes" else "No phone service")
    row["InternetService"] = pick(right, "Internet service", "InternetService")
    for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies"]:
        row[col] = ("No internet service" if row["InternetService"] == "No"
                    else right.selectbox(col, ["No", "Yes"]))
    p = score(pd.DataFrame([row]))[0]
    st.metric("Churn probability", f"{p:.1%}", border=True)
    st.progress(float(p))
    if p >= art["threshold"]:
        st.error("At risk. Consider a retention call or a longer-contract offer.")
    else:
        st.success("Below the risk threshold. No action needed now.")

elif page == "Batch scoring":
    file = st.file_uploader("Upload a CSV with the same columns as the training data", type="csv")
    if file:
        try:
            data = pd.read_csv(file)
            missing = [c for c in features if c not in data.columns]
            if missing:
                st.error(f"Add these missing columns and upload again: {', '.join(missing)}")
                st.stop()
            data["TotalCharges"] = pd.to_numeric(data.TotalCharges, errors="coerce").fillna(0)
            data["churn_probability"] = score(data).round(4)
            data["at_risk"] = data.churn_probability >= art["threshold"]
            st.metric("Customers at risk", f"{data.at_risk.sum():,} of {len(data):,}")
            st.dataframe(data, hide_index=True)
            download(data, "scored_customers.csv")
        except (ValueError, pd.errors.ParserError) as error:
            st.error(f"Could not score this file. Check the values and format. Details: {error}")