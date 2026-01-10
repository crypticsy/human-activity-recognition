"""2D floor plan visualization component."""

import streamlit as st
from streamlit_drawable_canvas import st_canvas

from src.config import (
    FONT_FAMILY,
    MOTION_CIRCLE_RADIUS,
    CANVAS_WIDTH,
    CANVAS_HEIGHT,
)
from src.utils.sensor_data import (
    get_rooms,
    get_doors,
    get_temperature_sensors,
    get_motion_sensors,
)


def render_2d_floor_plan(sensors_triggered):
    """Render the 2D floor plan with sensor visualization.

    Args:
        sensors_triggered: Set of triggered sensor names
    """
    st.markdown('<div class="viz-title">2D Floor Plan</div>', unsafe_allow_html=True)

    initial_drawing = {"objects": []}

    # Add rooms
    for room in get_rooms():
        rect = {
            "type": "rect",
            "left": room["left"],
            "top": room["top"],
            "width": room["width"],
            "height": room["height"],
            "fill": "rgba(173,216,230,0.4)",  # light blue
            "stroke": "black",
            "strokeWidth": 0,
            "name": room["name"],
        }
        initial_drawing["objects"].append(rect)

        if room["name"] != "":
            label = {
                "type": "textbox",
                "left": room["left"] + 5,
                "top": room["top"] + 5,
                "width": 100,
                "height": 100,
                "text": room["name"],
                "fontSize": 11,
                "fontFamily": FONT_FAMILY,
                "fill": "black",
            }
            initial_drawing["objects"].append(label)

    # Add doors
    for door in get_doors():
        rect = {
            "type": "rect",
            "left": door["left"],
            "top": door["top"],
            "width": door["width"],
            "height": door["height"],
            "fill": (
                "rgb(100,100,100)"
                if door["name"] not in sensors_triggered
                else "rgb(0, 128, 0)"
            ),
            "stroke": "black",
            "strokeWidth": 0,
            "name": door["name"],
        }
        initial_drawing["objects"].append(rect)

        label = {
            "type": "textbox",
            "left": door["left"] + 5,
            "top": door["top"] + 5,
            "width": 100,
            "height": 100,
            "text": door["name"],
            "fontSize": 10,
            "fontFamily": FONT_FAMILY,
            "fill": "white",
        }
        initial_drawing["objects"].append(label)

    # Add temperature sensors
    for temperature in get_temperature_sensors():
        react = {
            "type": "rect",
            "left": temperature["left"],
            "top": temperature["top"],
            "width": temperature["width"],
            "height": temperature["height"],
            "fill": (
                ""
                if temperature["name"] not in sensors_triggered
                else "rgba(255, 255, 255, 0.5)"
            ),
            "stroke": ("black"),
            "strokeWidth": 0,
            "name": temperature["name"],
        }
        initial_drawing["objects"].append(react)

        label = {
            "type": "textbox",
            "left": temperature["left"] + 5,
            "top": temperature["top"] + 5,
            "width": 100,
            "height": 100,
            "text": temperature["name"],
            "fontSize": 9,
            "fontFamily": FONT_FAMILY,
            "fill": (
                "rgb(105,105,105)"
                if temperature["name"] not in sensors_triggered
                else "black"
            ),
        }
        initial_drawing["objects"].append(label)

    # Add motion sensors
    for motion in get_motion_sensors():
        circle = {
            "type": "circle",
            "left": motion["left"],
            "top": motion["top"],
            "radius": (
                0
                if motion["name"] not in sensors_triggered
                else (
                    MOTION_CIRCLE_RADIUS
                    if "area" not in motion
                    else MOTION_CIRCLE_RADIUS * 5
                )
            ),
            "fill": (
                "rgba(255, 0, 0, 0.5)"
                if "area" not in motion
                else "rgba(255, 0, 0, 0.15)"
            ),
            "stroke": "black",
            "strokeWidth": 0,
            "name": motion["name"],
        }
        initial_drawing["objects"].append(circle)

        label = {
            "type": "textbox",
            "left": (
                (motion["left"] - 2) if "area" not in motion else (motion["left"] + 38)
            ),
            "top": (
                (motion["top"] + 25) if "area" not in motion else (motion["top"] + 45)
            ),
            "width": 100,
            "height": 100,
            "text": motion["name"],
            "fontSize": 9,
            "fontFamily": FONT_FAMILY,
            "fill": (
                "rgb(105,105,105)"
                if motion["name"] not in sensors_triggered
                else "black"
            ),
        }
        initial_drawing["objects"].append(label)

    # Create the canvas
    st_canvas(
        fill_color="rgba(255, 165, 0, 0.3)",
        stroke_width=1,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        initial_drawing=initial_drawing,
        update_streamlit=True,
        drawing_mode="point",
        key="canvas",
    )

    st.markdown('</div>', unsafe_allow_html=True)
