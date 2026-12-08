from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "economyr.pkl"
DATA_PATH = PROJECT_DIR / "india_macro_worldbank.csv"

st.set_page_config(page_title="India GDP Predictor", page_icon="📈", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH).sort_values("year")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("India GDP Predictor")
st.write(
    "Explore historical GDP and estimate GDP for a selected year using the "
    "project's trained linear regression model."
)

if not DATA_PATH.is_file():
    st.error(f"Dataset not found: {DATA_PATH.name}")
    st.stop()
if not MODEL_PATH.is_file():
    st.error(f"Trained model not found: {MODEL_PATH.name}")
    st.stop()

data = load_data()
if not {"year", "gdp_usd"}.issubset(data.columns):
    st.error("The dataset must contain 'year' and 'gdp_usd' columns.")
    st.stop()
if data.empty:
    st.error("The GDP dataset is empty.")
    st.stop()

latest = data.iloc[-1]
latest_year = int(latest["year"])

summary_columns = st.columns(2)
summary_columns[0].metric("Latest data year", latest_year)
summary_columns[1].metric("Latest recorded GDP", f"${latest['gdp_usd']:,.0f}")

st.divider()
st.subheader("GDP estimate")
selected_year = st.number_input(
    "Select a year",
    min_value=int(data["year"].min()),
    max_value=2100,
    value=min(latest_year + 1, 2100),
    step=1,
)

model = load_model()
estimate = float(model.predict(pd.DataFrame({"year": [selected_year]}))[0][0])
estimate_columns = st.columns(2)
estimate_columns[0].metric(
    f"Estimated GDP in {selected_year}",
    f"${estimate / 1_000_000_000_000:,.2f}T",
)
estimate_columns[1].metric("Estimated GDP (USD)", f"${estimate:,.0f}")
st.caption(
    "This estimate is generated from year alone using linear regression. "
    "It is a trend-based projection, not an official economic forecast."
)

st.divider()
st.subheader("Historical GDP")
st.line_chart(data.set_index("year")[["gdp_usd"]])

with st.expander("View historical data"):
    st.dataframe(data, hide_index=True)
