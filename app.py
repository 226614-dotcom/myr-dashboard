import streamlit as st
import pandas as pd
import altair as alt

st.set_page_config(page_title="MYR/USD Dashboard", layout="wide")
st.title("Malaysian Ringgit (MYR/USD) Prediction and Forecasting")
st.caption("CSC4600 Data Mining - Group 9 | Data: data.gov.my, noon middle rate, up to 18 Dec 2026")

history = pd.read_csv("history.csv", parse_dates=["date"])
pred = pd.read_csv("predictions.csv", parse_dates=["date"])
log = pd.read_csv("experiment_log.csv")
proj = pd.read_csv("projection.csv", parse_dates=["month"])
monthly = pd.read_csv("monthly.csv", parse_dates=["month"])

tab1, tab2, tab3 = st.tabs(["Overview", "Prediction", "Projection"])

with tab1:
    st.subheader("MYR/USD rate over time (RM per 1 USD)")
    first = history["date"].min().date()
    last = history["date"].max().date()
    start, end = st.slider("Pick a date range", first, last, (pd.Timestamp("2010-01-01").date(), last))
    view = history[(history["date"].dt.date >= start) & (history["date"].dt.date <= end)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest rate", f"{view['USD'].iloc[-1]:.4f}")
    c2.metric("Highest", f"{view['USD'].max():.4f}")
    c3.metric("Lowest", f"{view['USD'].min():.4f}")
    st.line_chart(view, x="date", y="USD")

with tab2:
    st.subheader("Next-day prediction on the test set (2024-2026)")
    knn_mae = (pred["actual"] - pred["knn"]).abs().mean()
    base_mae = (pred["actual"] - pred["baseline"]).abs().mean()
    c1, c2 = st.columns(2)
    c1.metric("KNN MAE (k = 172)", f"{knn_mae:.4f}")
    c2.metric("Baseline MAE (tomorrow = today)", f"{base_mae:.4f}")
    days = st.slider("Show the last N days", 30, len(pred), 90)
    recent = pred.tail(days).melt("date", var_name="line", value_name="rate")
    chart = alt.Chart(recent).mark_line().encode(x="date", y=alt.Y("rate", scale=alt.Scale(zero=False)), color="line")
    st.altair_chart(chart, width="stretch")
    st.subheader("Experiment log")
    st.dataframe(log, column_config={"CV MAE (mean)": st.column_config.NumberColumn(format="%.5f"), "CV MAE (std)": st.column_config.NumberColumn(format="%.5f"), "Training time (s)": st.column_config.NumberColumn(format="%.4f")})

with tab3:
    st.subheader("Monthly projection for the next 6 months")
    scenario = st.radio("Scenario", ["Normal", "Ringgit 3% weaker", "Ringgit 3% stronger"], horizontal=True)
    if scenario == "Normal":
        col = "ARIMA"
    elif scenario == "Ringgit 3% weaker":
        col = "What-if: ringgit 3% weaker"
    else:
        col = "What-if: ringgit 3% stronger"
    actual = monthly.tail(24).rename(columns={"USD": "Actual"})
    future = proj[["month", col]].rename(columns={col: "Projection"})
    both = pd.concat([actual, future]).melt("month", var_name="line", value_name="rate").dropna()
    chart = alt.Chart(both).mark_line(point=True).encode(x="month", y=alt.Y("rate", scale=alt.Scale(zero=False)), color="line")
    st.altair_chart(chart, width="stretch")
    usd = st.number_input("Payment in USD", value=10000)
    st.write(f"Cost in month 6: RM {usd * proj[col].iloc[-1]:,.2f}")
    st.dataframe(proj)
