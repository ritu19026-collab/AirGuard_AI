
import os
import numpy as np
import pandas as pd
import streamlit as st
import kagglehub



@st.cache_data
def load_aqi_data():

    st.write("Loading AQI Dataset...")

    path = kagglehub.dataset_download(
        "rohanrao/air-quality-data-in-india"
    )

    csv_file = None

    for name in ["city_day.csv", "station_day.csv"]:

        candidate = os.path.join(path, name)

        if os.path.exists(candidate):
            csv_file = candidate
            break

    if csv_file is None:
        raise FileNotFoundError(
            "AQI dataset CSV file not found!"
        )

    df = pd.read_csv(csv_file)

    if "City" not in df.columns:

        stations = pd.read_csv(
            os.path.join(path, "stations.csv")
        )

        df = df.merge(
            stations[["StationId", "City"]],
            on="StationId",
            how="left"
        )

    df["Date"] = pd.to_datetime(
        df["Date"], errors="coerce"
    )

    df["AQI"] = pd.to_numeric(
        df["AQI"], errors="coerce"
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=["Date", "City", "AQI"]
    )

    return df.sort_values("Date").reset_index(drop=True)
