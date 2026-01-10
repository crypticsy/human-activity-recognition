"""Data loading utilities."""

import os
import json
import pandas as pd
import streamlit as st


@st.cache_data
def load_data(base_data_path):
    """Load time series data and summary information.

    Args:
        base_data_path: Path to the data directory

    Returns:
        tuple: (normalized_data DataFrame, summary dict)
    """
    df = pd.read_csv(os.path.join(base_data_path, "time_series.csv"))
    df["sampled_time"] = pd.to_datetime(df["sampled_time"])

    df_ = pd.read_csv(os.path.join(base_data_path, "normalized_data.csv"))
    df_["sampled_time"] = df["sampled_time"]

    with open(os.path.join(base_data_path, "dataset_summary.json")) as f:
        summary = json.load(f)

    return df_, summary


def extract_triggered_sensors(data_row):
    """Extract triggered sensors from a data row.

    Args:
        data_row: Dictionary containing sensor data

    Returns:
        set: Set of triggered sensor names
    """
    sensors_triggered = set(
        x.split("-")[0]
        for x in data_row.keys()
        if (x.startswith("D") or x.startswith("T") or x.startswith("M"))
        and not pd.isna(data_row[x])
        and data_row[x] > 0
        and data_row[x] != "OFF"
        and data_row[x] != "CLOSED"
    )
    return sensors_triggered
