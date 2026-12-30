
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Sales Time Series Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Time Series Analysis Dashboard")
st.write("Interactive sales analysis with multiple filters and forecasting.")

# Generate sample dataset
np.random.seed(42)

dates = pd.date_range("2023-01-01", "2025-12-31")

n = len(dates)

df = pd.DataFrame({
    "Date": dates,
    "Sales": np.random.randint(1000, 10000, n),
    "Region": np.random.choice(
        ["North", "South", "East", "West"], n),
    "Product": np.random.choice(
        ["Laptop", "Mobile", "Tablet", "Headphones"], n),
    "Category": np.random.choice(
        ["Electronics", "Accessories", "Devices"], n),
    "Payment": np.random.choice(
        ["Cash", "UPI", "Card", "Net Banking"], n),
    "Customer_Type": np.random.choice(
        ["New", "Returning"], n),
    "Quantity": np.random.randint(1, 10, n)
})

df["Profit"] = (df["Sales"] * np.random.uniform(
    0.05, 0.30, n)).round(2)

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month_name()
df["Day"] = df["Date"].dt.day_name()

# Sidebar filters
st.sidebar.header("🔍 Dashboard Filters")

# Date filter
st.sidebar.subheader("Date Filter")

start_date = st.sidebar.date_input(
    "Start Date", df["Date"].min().date()
)

end_date = st.sidebar.date_input(
    "End Date", df["Date"].max().date()
)

# Region filter
region = st.sidebar.multiselect(
    "Select Region",
    df["Region"].unique(),
    default=list(df["Region"].unique())
)

# Product filter
product = st.sidebar.multiselect(
    "Select Product",
    df["Product"].unique(),
    default=list(df["Product"].unique())
)

# Category filter
category = st.sidebar.multiselect(
    "Select Category",
    df["Category"].unique(),
    default=list(df["Category"].unique())
)

# Payment filter
payment = st.sidebar.multiselect(
    "Payment Method",
    df["Payment"].unique(),
    default=list(df["Payment"].unique())
)

# Customer filter
customer = st.sidebar.multiselect(
    "Customer Type",
    df["Customer_Type"].unique(),
    default=list(df["Customer_Type"].unique())
)

# Sales range filter
min_sales = int(df["Sales"].min())
max_sales = int(df["Sales"].max())

sales_range = st.sidebar.slider(
    "Sales Range",
    min_sales,
    max_sales,
    (min_sales, max_sales)
)

# Quantity filter
quantity = st.sidebar.slider(
    "Quantity",
    1, 9, (1, 9)
)

# Apply filters
filtered = df[
    (df["Date"].dt.date >= start_date) &
    (df["Date"].dt.date <= end_date) &
    (df["Region"].isin(region)) &
    (df["Product"].isin(product)) &
    (df["Category"].isin(category)) &
    (df["Payment"].isin(payment)) &
    (df["Customer_Type"].isin(customer)) &
    (df["Sales"].between(*sales_range)) &
    (df["Quantity"].between(*quantity))
]

# Dashboard metrics
st.subheader("📌 Sales Overview")

if filtered.empty:
    st.warning("No data available for selected filters.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"₹{filtered['Sales'].sum():,.0f}")
col2.metric("Total Profit", f"₹{filtered['Profit'].sum():,.0f}")
col3.metric("Total Quantity", int(filtered["Quantity"].sum()))
col4.metric("Total Orders", len(filtered))

# Analysis selection
st.sidebar.subheader("📈 Analysis Type")

analysis = st.sidebar.selectbox(
    "Choose Analysis",
    [
        "Daily Sales",
        "Monthly Sales",
        "Yearly Sales",
        "Sales Trend",
        "Moving Average",
        "Region Analysis",
        "Product Analysis",
        "Profit Analysis",
        "Sales Forecast"
    ]
)

st.subheader(analysis)

# Daily Sales
if analysis == "Daily Sales":

    daily = filtered.groupby("Date")["Sales"].sum()

    st.line_chart(daily)

# Monthly Sales
elif analysis == "Monthly Sales":

    monthly = filtered.set_index("Date").resample("ME")["Sales"].sum()

    st.bar_chart(monthly)

# Yearly Sales
elif analysis == "Yearly Sales":

    yearly = filtered.groupby("Year")["Sales"].sum()

    st.bar_chart(yearly)

# Sales Trend
elif analysis == "Sales Trend":

    daily = filtered.groupby("Date")["Sales"].sum()

    fig, ax = plt.subplots()
    ax.plot(daily.index, daily.values, label="Sales")
    ax.set_title("Daily Sales Trend")
    ax.legend()
    plt.xticks(rotation=45)
    st.pyplot(fig)

# Moving Average
elif analysis == "Moving Average":

    daily = filtered.groupby("Date")["Sales"].sum()

    ma = daily.rolling(7).mean()

    fig, ax = plt.subplots()
    ax.plot(daily.index, daily.values, label="Sales")
    ax.plot(ma.index, ma.values, label="7 Day Average")
    ax.legend()
    st.pyplot(fig)

# Region Analysis
elif analysis == "Region Analysis":

    region_sales = filtered.groupby("Region")["Sales"].sum()

    st.bar_chart(region_sales)

# Product Analysis
elif analysis == "Product Analysis":

    product_sales = filtered.groupby("Product")["Sales"].sum()

    st.bar_chart(product_sales)

# Profit Analysis
elif analysis == "Profit Analysis":

    profit = filtered.groupby("Date")["Profit"].sum()

    st.line_chart(profit)

# Sales Forecast
elif analysis == "Sales Forecast":

    daily = filtered.groupby("Date")["Sales"].sum()

    if len(daily) < 2:
        st.warning("Select more dates to generate a forecast.")
    else:
        daily = daily.sort_index()

        X = np.arange(len(daily)).reshape(-1, 1)
        y = daily.values

        model = LinearRegression()
        model.fit(X, y)

        days = st.slider("Forecast Days", 7, 90, 30)

        future_X = np.arange(
            len(daily), len(daily) + days
        ).reshape(-1, 1)

        predictions = model.predict(future_X)

        future_dates = pd.date_range(
            daily.index[-1] + pd.Timedelta(days=1),
            periods=days
        )

        forecast = pd.DataFrame({
            "Date": future_dates,
            "Predicted Sales": predictions.round(2)
        })

        fig, ax = plt.subplots()
        ax.plot(daily.index, daily.values, label="Actual Sales")
        ax.plot(future_dates, predictions,
                label="Predicted Sales", color="red")
        ax.legend()
        ax.set_title("Future Sales Forecast")
        plt.xticks(rotation=45)
        st.pyplot(fig)

        st.dataframe(forecast)

# Dataset
st.subheader("📋 Filtered Sales Dataset")

st.dataframe(filtered, use_container_width=True)

# Download CSV
st.download_button(
    "⬇ Download Filtered Dataset",
    filtered.to_csv(index=False),
    "filtered_sales_data.csv",
    "text/csv"
)

st.success("Sales Analysis Completed Successfully!")
