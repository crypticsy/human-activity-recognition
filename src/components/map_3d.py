"""3D floor plan visualization component."""

import streamlit as st
import plotly.graph_objects as go

from src.config import WALL_HEIGHT_3D, CANVAS_HEIGHT
from src.utils.sensor_data import (
    get_rooms_for_3d,
    get_doors,
    get_motion_sensors,
)


def render_3d_floor_plan(sensors_triggered):
    """Render the 3D floor plan with sensor visualization.

    Args:
        sensors_triggered: Set of triggered sensor names
    """
    st.markdown('<div class="viz-title">3D Floor Plan</div>', unsafe_allow_html=True)

    fig = go.Figure()

    # Add rooms
    for room in get_rooms_for_3d():
        # Calculate corners from 2D coordinates
        # In 2D canvas: left=x (0 to 700), top=y (0 at top, 500 at bottom)
        # In 3D Plotly: x=left, y needs to be inverted (CANVAS_HEIGHT - top), z=height
        x_coords = [
            room["left"],
            room["left"] + room["width"],
            room["left"] + room["width"],
            room["left"]
        ]
        # Invert y-axis: canvas top=0 → plotly y=500, canvas top=500 → plotly y=0
        y_coords = [
            CANVAS_HEIGHT - room["top"],
            CANVAS_HEIGHT - room["top"],
            CANVAS_HEIGHT - (room["top"] + room["height"]),
            CANVAS_HEIGHT - (room["top"] + room["height"])
        ]

        # Floor outline
        x = x_coords + [x_coords[0]]
        y = y_coords + [y_coords[0]]
        z_floor = [0] * 5

        fig.add_trace(
            go.Scatter3d(
                x=x, y=y, z=z_floor,
                mode="lines",
                line=dict(color="rgba(0,0,0,0.8)", width=3),
                showlegend=False,
                hoverinfo="text",
                hovertext=room["name"],
            )
        )

        # Walls (vertical lines at corners)
        for i in range(4):
            fig.add_trace(
                go.Scatter3d(
                    x=[x_coords[i], x_coords[i]],
                    y=[y_coords[i], y_coords[i]],
                    z=[0, WALL_HEIGHT_3D],
                    mode="lines",
                    line=dict(color="rgba(100,100,100,0.6)", width=2),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        # Ceiling outline
        z_ceiling = [WALL_HEIGHT_3D] * 5
        fig.add_trace(
            go.Scatter3d(
                x=x, y=y, z=z_ceiling,
                mode="lines",
                line=dict(color="rgba(0,0,0,0.8)", width=3),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        # Floor surface
        fig.add_trace(
            go.Mesh3d(
                x=x_coords,
                y=y_coords,
                z=[0] * 4,
                opacity=0.7,
                color=room["color"],
                showlegend=False,
                hoverinfo="text",
                hovertext=room["name"],
            )
        )

        # Room label at center (with inverted y)
        center_x = room["left"] + room["width"] / 2
        center_y = CANVAS_HEIGHT - (room["top"] + room["height"] / 2)
        fig.add_trace(
            go.Scatter3d(
                x=[center_x],
                y=[center_y],
                z=[WALL_HEIGHT_3D + 10],
                mode="text",
                text=[room["name"]],
                textfont=dict(size=10, color="rgba(0,0,0,0.9)"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Add motion sensors at exact 2D positions
    active_motion_x, active_motion_y, active_motion_z, active_motion_names = [], [], [], []
    inactive_motion_x, inactive_motion_y, inactive_motion_z, inactive_motion_names = [], [], [], []

    for sensor in get_motion_sensors():
        # Use exact 2D coordinates: left -> x, invert top -> y
        if sensor["name"] in sensors_triggered:
            active_motion_x.append(sensor["left"])
            active_motion_y.append(CANVAS_HEIGHT - sensor["top"])
            active_motion_z.append(40)
            active_motion_names.append(sensor["name"])
        else:
            inactive_motion_x.append(sensor["left"])
            inactive_motion_y.append(CANVAS_HEIGHT - sensor["top"])
            inactive_motion_z.append(40)
            inactive_motion_names.append(sensor["name"])

    if active_motion_x:
        fig.add_trace(
            go.Scatter3d(
                x=active_motion_x, y=active_motion_y, z=active_motion_z,
                mode="markers+text",
                marker=dict(size=10, color="red", symbol="circle", line=dict(color="darkred", width=2)),
                text=active_motion_names,
                textposition="top center",
                textfont=dict(size=7, color="red"),
                name="Active Motion",
                hoverinfo="text",
                hovertext=[f"{name} (ACTIVE)" for name in active_motion_names],
            )
        )

    if inactive_motion_x:
        fig.add_trace(
            go.Scatter3d(
                x=inactive_motion_x, y=inactive_motion_y, z=inactive_motion_z,
                mode="markers",
                marker=dict(size=5, color="lightgray", symbol="circle", opacity=0.5),
                name="Inactive Motion",
                hoverinfo="text",
                hovertext=[f"{name} (inactive)" for name in inactive_motion_names],
            )
        )

    # Add door sensors at exact 2D positions (center of door)
    active_door_x, active_door_y, active_door_z, active_door_names = [], [], [], []

    for door in get_doors():
        if door["name"] in sensors_triggered:
            # Calculate center of door from 2D coordinates and invert y
            center_x = door["left"] + door["width"] / 2
            center_y = CANVAS_HEIGHT - (door["top"] + door["height"] / 2)

            active_door_x.append(center_x)
            active_door_y.append(center_y)
            active_door_z.append(40)
            active_door_names.append(door["name"])

    if active_door_x:
        fig.add_trace(
            go.Scatter3d(
                x=active_door_x, y=active_door_y, z=active_door_z,
                mode="markers+text",
                marker=dict(size=8, color="green", symbol="square", line=dict(color="darkgreen", width=2)),
                text=active_door_names,
                textposition="top center",
                textfont=dict(size=7, color="green"),
                name="Active Door",
                hoverinfo="text",
                hovertext=[f"{name} (OPEN)" for name in active_door_names],
            )
        )

    # Update layout with better visibility
    fig.update_layout(
        scene=dict(
            xaxis=dict(
                title="",
                showgrid=True,
                gridcolor="rgba(128,128,128,0.3)",
                showticklabels=False,
                showbackground=True,
                backgroundcolor="rgba(240,240,240,0.5)",
            ),
            yaxis=dict(
                title="",
                showgrid=True,
                gridcolor="rgba(128,128,128,0.3)",
                showticklabels=False,
                showbackground=True,
                backgroundcolor="rgba(240,240,240,0.5)",
            ),
            zaxis=dict(
                title="",
                showgrid=True,
                gridcolor="rgba(128,128,128,0.3)",
                showticklabels=False,
                showbackground=True,
                backgroundcolor="rgba(240,240,240,0.5)",
                range=[0, 120]
            ),
            # Position camera to show front face of floor plan
            camera=dict(
                eye=dict(x=0, y=-2.5, z=2),
                center=dict(x=0, y=0, z=0)
            ),
            aspectmode="manual",
            aspectratio=dict(x=2, y=1.5, z=0.5),
        ),
        showlegend=True,
        legend=dict(
            x=0.7,
            y=0.95,
            font=dict(size=9, color="rgba(0,0,0,0.8)"),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1
        ),
        height=500,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)
