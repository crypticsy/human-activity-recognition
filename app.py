"""Main application file for Human Activity Recognition dashboard."""

import os
import joblib
import streamlit as st

from src.components.styles import apply_custom_css
from src.components.metrics import render_metrics
from src.components.map_2d import render_2d_floor_plan
from src.components.map_3d import render_3d_floor_plan
from src.utils.data_loader import load_data, extract_triggered_sensors

# Page configuration
st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Apply custom CSS
apply_custom_css()

# Header
st.markdown('<div class="main-header">Human Activity Recognition</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Real-time monitoring of home activities using IoT sensors</div>', unsafe_allow_html=True)

# Dataset and model information
st.markdown(
    """
    <div class="dataset-info">
        <strong>Dataset:</strong> <a href="http://casas.wsu.edu/datasets/" target="_blank">CASAS Aruba Smart Home Dataset</a>
        | <strong>Model:</strong> XGBoost Classifier trained on time-series sensor data from 31 sensors (motion, door, temperature)
        | <strong>Activities:</strong> 11 daily living activities including eating, sleeping, working, etc.
    </div>
    """,
    unsafe_allow_html=True,
)

# Data paths
base_data_path = os.path.join(os.path.dirname(__file__), "data")

# Load data
normalized_data, summary = load_data(base_data_path)

# Compact filters row
filter_col1, filter_col2 = st.columns([2, 4])

with filter_col1:
    activity_choice = st.pills(
        "Filter by Activity",
        list(summary["activity_encoder"].keys()),
        selection_mode="multi",
    )

with filter_col2:
    # Filter data based on activity selection
    filtered_data = normalized_data.copy()
    if activity_choice:
        encoded_activity_choices = [
            summary["activity_encoder"][activity] for activity in activity_choice
        ]
        filtered_data = filtered_data[
            filtered_data["activity_label"].isin(encoded_activity_choices)
        ]

    # Time selector
    user_time = st.select_slider(
        "Select Date and Time",
        options=filtered_data["sampled_time"].dt.strftime("%d %b, %Y %H:%M:%S").tolist(),
    )

# Get data for selected time
data = filtered_data[filtered_data["sampled_time"] == user_time].to_dict(
    orient="records"
)

if data:
    # Extract triggered sensors
    sensors_triggered = extract_triggered_sensors(data[0])

    # Get actual activity
    actual_activity = summary["activity_decoder"][str(data[0]["activity_label"])]

    # Make prediction
    model = joblib.load(os.path.join(base_data_path, "model.pkl"))
    model_data = normalized_data.iloc[
        filtered_data[filtered_data["sampled_time"] == user_time].index[0], :
    ].to_list()[1:-1]
    prediction = model.predict([model_data])
    predicted_activity = summary["activity_decoder"][str(prediction[0])]

    # Main layout: Metrics | 2D Map | 3D Map
    metrics_col, map_2d_col, map_3d_col = st.columns([2, 7, 5])

    with metrics_col:
        render_metrics(actual_activity, predicted_activity, sensors_triggered, user_time)

    with map_2d_col:
        render_2d_floor_plan(sensors_triggered)

    with map_3d_col:
        render_3d_floor_plan(sensors_triggered)

else:
    st.info("No data available for the selected time period.")
