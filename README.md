# TCS Advanced Quarterly Results Prediction

An educational Streamlit dashboard that forecasts TCS quarterly Revenue, Net Profit and EPS using Scikit-learn.

## Advanced filters and features
- Upload your own quarterly CSV dataset.
- Select which quarters to include in the forecast.
- Select financial metrics to display.
- Choose Linear Regression, Random Forest or Gradient Boosting.
- Forecast 1 to 4 quarters ahead.
- Apply a manual what-if scenario adjustment from -20% to +20%.
- Switch between line and bar charts.
- Toggle historical trend lines and detailed forecast tables.
- Download forecast results as CSV.

## Files
- `app.py` — Streamlit application
- `tcs_quarterly_data.csv` — sample dataset
- `requirements.txt` — dependencies

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Open the local URL shown in the terminal, usually http://localhost:8501.

## CSV format
The uploaded CSV must contain:
- `Quarter`
- `Revenue`
- `Net Profit`
- `EPS`

Use one row per quarter in chronological order. Revenue and Net Profit should use a consistent unit (the included sample uses ₹ crore).

## Important limitations
The included dataset has only three observations. This is not enough to validate a forecasting model or make dependable financial predictions. Random Forest and Gradient Boosting may overfit badly with such a small dataset. For a stronger project, use at least 12–20 verified historical quarterly observations, keep the data chronological, and evaluate predictions on held-out quarters. Verify all sample figures against official TCS filings. Outputs are educational estimates, not official results or investment advice.
