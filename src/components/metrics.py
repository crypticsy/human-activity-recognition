"""Metrics display component."""

import streamlit as st


def render_metrics(actual_activity, predicted_activity, sensors_triggered, current_time=None):
    """Render the metrics cards vertically with detailed information.

    Args:
        actual_activity: The actual activity label
        predicted_activity: The predicted activity label
        sensors_triggered: Set of triggered sensor names
        current_time: Current timestamp (optional)
    """
    # Time information
    if current_time:
        st.markdown(
            f"""
            <div class="time-info">
                <i class="fa-solid fa-clock"></i> <strong>{current_time}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Actual activity
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title"><i class="fa-solid fa-bullseye"></i> Actual Activity</div>
            <div class="metric-value">{actual_activity}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Predicted activity
    st.markdown(
        f"""
        <div class="metric-card-success">
            <div class="metric-title"><i class="fa-solid fa-brain"></i> Predicted Activity</div>
            <div class="metric-value">{predicted_activity}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Prediction status
    is_correct = actual_activity == predicted_activity
    accuracy_text = "Match" if is_correct else "Mismatch"
    card_class = "metric-card-success" if is_correct else "metric-card-warning"
    icon = "fa-check-circle" if is_correct else "fa-times-circle"

    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="metric-title"><i class="fa-solid {icon}"></i> Prediction Status</div>
            <div class="metric-value">{accuracy_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Active sensors summary
    motion_sensors = sorted([s for s in sensors_triggered if s.startswith("M")])
    door_sensors = sorted([s for s in sensors_triggered if s.startswith("D")])
    temp_sensors = sorted([s for s in sensors_triggered if s.startswith("T")])

    sensors_text = f"M:{len(motion_sensors)} D:{len(door_sensors)} T:{len(temp_sensors)}"

    st.markdown(
        f"""
        <div class="metric-card-info">
            <div class="metric-title"><i class="fa-solid fa-wifi"></i> Active Sensors</div>
            <div class="metric-value">{len(sensors_triggered)}</div>
            <div class="sensor-list">{sensors_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Detailed sensor breakdown
    st.markdown('<div class="sensor-section">', unsafe_allow_html=True)

    # Motion sensors
    st.markdown('<div class="sensor-section-title"><i class="fa-solid fa-person-walking"></i> Motion Sensors</div>', unsafe_allow_html=True)
    if motion_sensors:
        for sensor in motion_sensors[:5]:  # Show first 5
            st.markdown(f'<div class="sensor-item active">{sensor}</div>', unsafe_allow_html=True)
        if len(motion_sensors) > 5:
            st.markdown(f'<div class="sensor-item">+{len(motion_sensors) - 5} more</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sensor-item">No motion detected</div>', unsafe_allow_html=True)

    # Door sensors
    st.markdown('<div class="sensor-section-title" style="margin-top: 10px;"><i class="fa-solid fa-door-open"></i> Door Sensors</div>', unsafe_allow_html=True)
    if door_sensors:
        for sensor in door_sensors:
            st.markdown(f'<div class="sensor-item active">{sensor}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sensor-item">All doors closed</div>', unsafe_allow_html=True)

    # Temperature sensors
    st.markdown('<div class="sensor-section-title" style="margin-top: 10px;"><i class="fa-solid fa-temperature-half"></i> Temperature Sensors</div>', unsafe_allow_html=True)
    if temp_sensors:
        for sensor in temp_sensors:
            st.markdown(f'<div class="sensor-item active">{sensor}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sensor-item">No events</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
