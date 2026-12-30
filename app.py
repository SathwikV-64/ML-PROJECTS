import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

st.set_page_config(page_title="TCS Advanced Quarterly Forecast", page_icon="📊", layout="wide")

st.title("📊 TCS Advanced Quarterly Results Prediction")
st.caption("Interactive financial forecasting dashboard using Machine Learning")

DEFAULT_DATA = pd.DataFrame({
    "Quarter": ["Q4 FY26", "Q1 FY27", "Q2 FY27"],
    "Revenue": [70698, 72275, 73188],
    "Net Profit": [13718, 13349, 13884],
    "EPS": [37.92, 36.90, 38.37]
})

METRICS = ["Revenue", "Net Profit", "EPS"]

def clean_data(df):
    required = ["Quarter", "Revenue", "Net Profit", "EPS"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"
    result = df[required].copy()
    for col in METRICS:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result["Quarter"] = result["Quarter"].astype(str)
    if result.isnull().any().any():
        return None, "Dataset contains blank or non-numeric values."
    if (result[METRICS] <= 0).any().any():
        return None, "Revenue, Net Profit and EPS must be positive."
    if len(result) < 3:
        return None, "At least three quarterly records are required."
    return result.reset_index(drop=True), None

def make_model(model_name):
    if model_name == "Random Forest":
        return RandomForestRegressor(n_estimators=150, max_depth=3, random_state=42)
    if model_name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42)
    return LinearRegression()

# Sidebar controls
st.sidebar.header("⚙️ Advanced Filters & Controls")
uploaded = st.sidebar.file_uploader("Upload your TCS quarterly CSV", type=["csv"])
if uploaded is not None:
    try:
        source_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    source_df = DEFAULT_DATA.copy()

data, error = clean_data(source_df)
if error:
    st.error(error)
    st.info("Required columns: Quarter, Revenue, Net Profit, EPS.")
    st.stop()

st.sidebar.subheader("Historical data filters")
quarter_options = data["Quarter"].tolist()
selected_quarters = st.sidebar.multiselect(
    "Select quarters to include",
    options=quarter_options,
    default=quarter_options
)
if len(selected_quarters) < 3:
    st.warning("Select at least three quarters for forecasting. Showing the full dataset until then.")
    filtered = data.copy()
else:
    filtered = data[data["Quarter"].isin(selected_quarters)].copy()
    filtered = filtered.sort_index()

metric_choice = st.sidebar.multiselect(
    "Financial metrics to display",
    options=METRICS,
    default=METRICS
)
if not metric_choice:
    metric_choice = METRICS

st.sidebar.subheader("Forecast settings")
model_name = st.sidebar.selectbox(
    "ML algorithm",
    ["Linear Regression", "Random Forest", "Gradient Boosting"]
)
horizon = st.sidebar.slider("Forecast horizon (quarters)", min_value=1, max_value=4, value=1)
scenario_pct = st.sidebar.slider(
    "Scenario adjustment (%)",
    min_value=-20, max_value=20, value=0, step=1,
    help="Applies a what-if adjustment to the model forecast; it is not a model prediction."
)
show_trend = st.sidebar.checkbox("Show historical trend line", value=True)
show_table = st.sidebar.checkbox("Show detailed prediction table", value=True)
chart_style = st.sidebar.selectbox("Chart type", ["Line chart", "Bar chart"])

st.header("1. Historical Quarterly Data")
st.dataframe(filtered, use_container_width=True, hide_index=True)

# Basic KPI summary
k1, k2, k3 = st.columns(3)
k1.metric("Quarters selected", len(filtered))
k2.metric("Latest quarter", str(filtered["Quarter"].iloc[-1]))
k3.metric("Forecast algorithm", model_name)

if len(filtered) < 3:
    st.stop()

# Fit separate model for each selected metric
X = np.arange(len(filtered)).reshape(-1, 1)
future_X = np.arange(len(filtered), len(filtered) + horizon).reshape(-1, 1)

predictions = {}
models = {}
for metric in METRICS:
    model = make_model(model_name)
    y = filtered[metric].to_numpy(dtype=float)
    model.fit(X, y)
    raw = np.asarray(model.predict(future_X), dtype=float)
    adjusted = np.maximum(0, raw * (1 + scenario_pct / 100))
    predictions[metric] = adjusted
    models[metric] = model

future_labels = [f"Forecast +{i}" for i in range(1, horizon + 1)]
latest = filtered.iloc[-1]

st.header("2. Forecast Summary")
display_metric = metric_choice
cols = st.columns(len(display_metric))
for col, metric in zip(cols, display_metric):
    col.metric(
        f"{metric} – next quarter",
        f"{predictions[metric][0]:,.2f}",
        help="Forecast in the same unit as the historical data."
    )

st.caption(
    f"Model: {model_name} | Forecast horizon: {horizon} quarter(s) | "
    f"What-if adjustment: {scenario_pct:+d}%"
)

st.header("3. Forecast Charts")
for metric in display_metric:
    fig, ax = plt.subplots(figsize=(10, 4))
    if chart_style == "Line chart":
        ax.plot(filtered["Quarter"], filtered[metric], marker="o", label="Historical")
        ax.plot(future_labels, predictions[metric], marker="o", linestyle="--", label="Forecast")
        if show_trend and len(filtered) >= 3:
            trend_model = LinearRegression().fit(X, filtered[metric].to_numpy(dtype=float))
            ax.plot(filtered["Quarter"], trend_model.predict(X), linestyle=":", label="Linear trend")
    else:
        labels = filtered["Quarter"].tolist() + future_labels
        values = filtered[metric].tolist() + predictions[metric].tolist()
        ax.bar(labels, values, label=metric)
    ax.set_title(f"TCS {metric}: Historical vs Forecast")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

# Forecast table and downloadable output
rows = []
for step, label in enumerate(future_labels):
    row = {"Forecast Period": label}
    for metric in METRICS:
        row[metric] = round(float(predictions[metric][step]), 2)
    rows.append(row)
forecast_df = pd.DataFrame(rows)

st.header("4. Forecast Details")
if show_table:
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

csv_bytes = forecast_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download forecast CSV",
    data=csv_bytes,
    file_name="TCS_advanced_quarterly_forecast.csv",
    mime="text/csv"
)

# Growth analysis for first forecast period
st.header("5. Growth Analysis vs Latest Selected Quarter")
growth_cols = st.columns(len(display_metric))
for col, metric in zip(growth_cols, display_metric):
    growth = (predictions[metric][0] - float(latest[metric])) / float(latest[metric]) * 100
    col.metric(f"{metric} change", f"{growth:+.2f}%")

# Data quality / project guidance
with st.expander("ℹ️ Model information and limitations"):
    st.write(
        """
        - Linear Regression fits a straight-line trend.
        - Random Forest and Gradient Boosting are included for model comparison demonstrations.
        - With only three quarters, tree-based models can overfit and none of the algorithms can be
          evaluated reliably. Use several years of verified quarterly results for a meaningful project.
        - Scenario adjustment is a manual what-if control, not a statistically learned factor.
        - Forecasts are educational estimates, not official TCS results or investment advice.
        """
    )

st.info(
    "For a stronger academic project, use at least 12–20 verified quarterly observations, "
    "keep the quarters in chronological order, and add holdout testing before comparing models."
)
st.caption("Built with Streamlit, Pandas, NumPy, Matplotlib and Scikit-learn.")
