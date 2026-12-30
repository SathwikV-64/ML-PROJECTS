import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Sales & Sentiment Dashboard", page_icon="📊", layout="wide")
st.title("📊 Advanced Sales & Customer Sentiment Dashboard")
st.write("Explore sales performance, filter customer feedback, and predict review sentiment.")

DATA_PATH = Path(__file__).parent / "data" / "sales_reviews.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df["Revenue"] = df["Quantity"] * df["Unit_Price"]
    return df

@st.cache_resource
def train_model(reviews, labels):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(reviews, labels)
    return model

data = load_data()
model = train_model(data["Review"], data["Sentiment"])

st.sidebar.header("🔎 Dashboard Filters")
st.sidebar.caption("All selections are applied to the KPIs, charts, and table.")

date_min, date_max = data.Date.min().date(), data.Date.max().date()
date_range = st.sidebar.date_input("Date range", (date_min, date_max), min_value=date_min, max_value=date_max)

def multi_filter(label, column):
    options = sorted(data[column].dropna().unique().tolist())
    return st.sidebar.multiselect(label, options, default=options)

products = multi_filter("Product", "Product")
categories = multi_filter("Category", "Category")
regions = multi_filter("Region", "Region")
channels = multi_filter("Sales channel", "Sales_Channel")
payments = multi_filter("Payment method", "Payment_Method")
sentiments = multi_filter("Sentiment", "Sentiment")

st.sidebar.subheader("Numeric filters")
price_range = st.sidebar.slider("Unit price (₹)", int(data.Unit_Price.min()), int(data.Unit_Price.max()), (int(data.Unit_Price.min()), int(data.Unit_Price.max())))
quantity_range = st.sidebar.slider("Quantity", int(data.Quantity.min()), int(data.Quantity.max()), (int(data.Quantity.min()), int(data.Quantity.max())))
revenue_range = st.sidebar.slider("Order revenue (₹)", int(data.Revenue.min()), int(data.Revenue.max()), (int(data.Revenue.min()), int(data.Revenue.max())))
rating_range = st.sidebar.slider("Customer rating", 1, 5, (1, 5))
search_text = st.sidebar.text_input("Search review text")

filtered = data.copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    filtered = filtered[filtered.Date.dt.date.between(date_range[0], date_range[1])]
filtered = filtered[
    filtered.Product.isin(products) & filtered.Category.isin(categories) &
    filtered.Region.isin(regions) & filtered.Sales_Channel.isin(channels) &
    filtered.Payment_Method.isin(payments) & filtered.Sentiment.isin(sentiments) &
    filtered.Unit_Price.between(*price_range) & filtered.Quantity.between(*quantity_range) &
    filtered.Revenue.between(*revenue_range) & filtered.Rating.between(*rating_range)
]
if search_text.strip():
    filtered = filtered[filtered.Review.str.contains(search_text.strip(), case=False, na=False)]
if st.sidebar.button("Reset all filters"):
    st.rerun()

st.subheader("Key Performance Indicators")
a, b, c, d, e = st.columns(5)
a.metric("Total Revenue", f"₹{filtered.Revenue.sum():,.0f}")
b.metric("Orders", f"{len(filtered):,}")
c.metric("Units Sold", f"{filtered.Quantity.sum():,}")
d.metric("Average Rating", f"{filtered.Rating.mean():.2f}/5" if len(filtered) else "N/A")
e.metric("Positive Reviews", f"{filtered.Sentiment.eq('Positive').mean()*100:.1f}%" if len(filtered) else "N/A")

if filtered.empty:
    st.warning("No records match these filters. Please change or reset the filters.")
else:
    st.subheader("Sales and Sentiment Charts")
    left, right = st.columns(2)
    with left:
        st.markdown("**Revenue by product**")
        st.bar_chart(filtered.groupby("Product").Revenue.sum().sort_values(ascending=False))
    with right:
        st.markdown("**Sentiment distribution**")
        st.bar_chart(filtered.Sentiment.value_counts())
    left, right = st.columns(2)
    with left:
        st.markdown("**Monthly revenue trend**")
        monthly = filtered.assign(Month=filtered.Date.dt.to_period("M").astype(str)).groupby("Month").Revenue.sum()
        st.line_chart(monthly)
    with right:
        st.markdown("**Revenue by category**")
        st.bar_chart(filtered.groupby("Category").Revenue.sum().sort_values(ascending=False))

    st.subheader("Filtered Sales Records")
    st.dataframe(filtered.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download filtered data as CSV", filtered.to_csv(index=False).encode("utf-8"), "filtered_sales_sentiment.csv", "text/csv")

st.divider()
st.subheader("🤖 Live Customer Review Sentiment Prediction")
review = st.text_area("Enter a customer review", placeholder="The product is excellent and delivery was fast.")
if st.button("Analyze review", type="primary"):
    if review.strip():
        prediction = model.predict([review])[0]
        probabilities = model.predict_proba([review])[0]
        class_names = model.named_steps["classifier"].classes_
        confidence = probabilities[list(class_names).index(prediction)] * 100
        if prediction == "Positive":
            st.success(f"Predicted sentiment: {prediction} | Model confidence: {confidence:.1f}%")
        elif prediction == "Negative":
            st.error(f"Predicted sentiment: {prediction} | Model confidence: {confidence:.1f}%")
        else:
            st.info(f"Predicted sentiment: {prediction} | Model confidence: {confidence:.1f}%")
    else:
        st.warning("Please enter a review.")

st.caption("Educational demo using a small synthetic dataset. Predictions and confidence scores are not suitable for business-critical decisions.")
