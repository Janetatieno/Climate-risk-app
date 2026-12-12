import json

import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

from features import create_features

st.set_page_config(page_title="Climate Sensitivity Predictor")


@st.cache_resource
def load_everything():
    model = CatBoostClassifier()
    model.load_model("climate_model_v2.cbm")
    with open("prep_info.json") as f:
        prep = json.load(f)
    return model, prep


model, prep = load_everything()

st.title("Climate Sensitivity Predictor")
st.write(
    "Enter the details of a record to estimate the chance that the "
    "death was climate sensitive. This is a planning guide, not a "
    "final verdict on any one case."
)

st.subheader("About the person and place")
col1, col2 = st.columns(2)
with col1:
    zone = st.selectbox("Zone", ["Rural", "Urban"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=0.0, max_value=120.0, value=30.0)
    deathdate = st.date_input("Date of death")
with col2:
    location = st.selectbox("Location", prep["locations"])
    latitude = st.number_input("Latitude", value=0.58, format="%.5f")
    longitude = st.number_input("Longitude", value=33.55, format="%.5f")
    elevation = st.number_input("Elevation (metres)", value=1100)
    slope = st.number_input("Slope", value=2.0)

st.subheader("Weather on the day")
col3, col4 = st.columns(2)
with col3:
    avg_temperature = st.number_input("Average temperature", value=22.0)
    max_temperature = st.number_input("Maximum temperature", value=27.0)
with col4:
    min_temperature = st.number_input("Minimum temperature", value=18.0)
    precipitation = st.number_input("Precipitation", value=0.3)

st.subheader("Recent climate summaries")
col5, col6, col7 = st.columns(3)
with col5:
    tavg_7d = st.number_input("Average temp, last 7 days", value=22.0)
    tavg_30d = st.number_input("Average temp, last 30 days", value=22.0)
    tavg_90d = st.number_input("Average temp, last 90 days", value=22.0)
    tmax_30d = st.number_input("Highest temp, last 30 days", value=28.0)
    tmin_30d = st.number_input("Lowest temp, last 30 days", value=17.0)
    temp_range_mean_30d = st.number_input("Mean daily temp range, 30 days", value=9.0)
with col6:
    rain_sum_7d = st.number_input("Rain total, last 7 days", value=10.0)
    rain_sum_30d = st.number_input("Rain total, last 30 days", value=80.0)
    rain_sum_90d = st.number_input("Rain total, last 90 days", value=250.0)
    rain_days_30d = st.number_input("Rainy days, last 30 days", value=10)
    max_daily_rain_30d = st.number_input("Heaviest day of rain, 30 days", value=20.0)
with col7:
    hot_days_30d = st.number_input("Hot days, last 30 days", value=5)
    ndvi_30d = st.number_input("Vegetation index, 30 days", value=0.6)
    ndvi_90d = st.number_input("Vegetation index, 90 days", value=0.6)

if st.button("Predict"):
    record = pd.DataFrame(
        [
            {
                "ID": "new_record",
                "zone": zone,
                "gender": gender,
                "deathdate": str(deathdate),
                "age": age,
                "avg_temperature": avg_temperature,
                "max_temperature": max_temperature,
                "min_temperature": min_temperature,
                "precipitation": precipitation,
                "latitude": latitude,
                "longitude": longitude,
                "location": location,
                "elevation": elevation,
                "hot_days_30d": hot_days_30d,
                "max_daily_rain_30d": max_daily_rain_30d,
                "ndvi_30d": ndvi_30d,
                "ndvi_90d": ndvi_90d,
                "rain_days_30d": rain_days_30d,
                "rain_sum_30d": rain_sum_30d,
                "rain_sum_7d": rain_sum_7d,
                "rain_sum_90d": rain_sum_90d,
                "slope": slope,
                "tavg_30d": tavg_30d,
                "tavg_7d": tavg_7d,
                "tavg_90d": tavg_90d,
                "temp_range_mean_30d": temp_range_mean_30d,
                "tmax_30d": tmax_30d,
                "tmin_30d": tmin_30d,
            }
        ]
    )

    # Prepare the record exactly like the training data
    X_new = create_features(record)
    X_new = X_new[prep["columns"]]

    for col in prep["categorical_columns"]:
        X_new[col] = X_new[col].fillna("Unknown").astype(str)
    for col, value in prep["medians"].items():
        X_new[col] = X_new[col].fillna(value)

    probability = float(model.predict_proba(X_new)[:, 1][0])

    st.metric("Chance of being climate sensitive", f"{probability:.0%}")
    if probability >= 0.5:
        st.warning("The model leans towards climate sensitive.")
    else:
        st.success("The model leans towards not climate sensitive.")
