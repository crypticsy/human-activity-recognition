"""CSS styles for the application."""

import streamlit as st


def apply_custom_css():
    """Apply custom CSS styling to the application."""
    st.markdown(
        """
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 1rem;
                padding-left: 3vw;
                padding-right: 3vw;
            }

            .main-header {
                font-size: 24px;
                font-weight: 700;
                color: #a0abba;
                margin-bottom: 3px;
            }

            .sub-header {
                font-size: 13px;
                color: #6b7280;
                margin-bottom: 8px;
            }

            .dataset-info {
                background: #f9fafb;
                border-left: 3px solid #6366f1;
                padding: 10px 15px;
                border-radius: 6px;
                margin-bottom: 15px;
                font-size: 12px;
                color: #4b5563;
            }

            .dataset-info strong {
                color: #1f2937;
            }

            .dataset-info a {
                color: #6366f1;
                text-decoration: none;
            }

            .dataset-info a:hover {
                text-decoration: underline;
            }

            .metric-card {
                background: #f9fafb;
                border-left: 3px solid #6366f1;
                padding: 8px 12px;
                border-radius: 6px;
                margin: 5px 0;
            }

            .metric-card-success {
                background: #f0fdf4;
                border-left: 3px solid #10b981;
                padding: 8px 12px;
                border-radius: 6px;
                margin: 5px 0;
            }

            .metric-card-warning {
                background: #fef3c7;
                border-left: 3px solid #f59e0b;
                padding: 8px 12px;
                border-radius: 6px;
                margin: 5px 0;
            }

            .metric-card-info {
                background: #eff6ff;
                border-left: 3px solid #3b82f6;
                padding: 8px 12px;
                border-radius: 6px;
                margin: 5px 0;
            }

            .metric-title {
                font-size: 10px;
                font-weight: 600;
                color: #6b7280;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                margin-bottom: 2px;
            }

            .metric-value {
                font-size: 16px;
                font-weight: 700;
                color: #1f2937;
            }

            .sensor-list {
                font-size: 11px;
                color: #a0abba;
                margin-top: 3px;
            }

            .viz-title {
                font-size: 12px;
                font-weight: 600;
                color: var(--text-color, #374151);
                margin-bottom: 6px;
            }

            /* Dark mode support - Streamlit specific */
            [data-theme="dark"] .viz-container,
            [data-testid="stAppViewContainer"][data-theme="dark"] .viz-container {
                background: #1f2937;
                box-shadow: 0 1px 3px rgba(0,0,0,0.3);
            }

            [data-theme="dark"] .viz-title,
            [data-testid="stAppViewContainer"][data-theme="dark"] .viz-title {
                color: #e5e7eb;
            }

            /* Dark mode support - General */
            @media (prefers-color-scheme: dark) {
                .viz-title {
                    color: #e5e7eb;
                }

                .dataset-info {
                    background: #1f2937;
                    color: #d1d5db;
                }

                .dataset-info strong {
                    color: #f3f4f6;
                }

                .dataset-info a {
                    color: #818cf8;
                }

                .metric-card {
                    background: #1f2937;
                    color: #e5e7eb;
                }

                .metric-card-success {
                    background: #064e3b;
                    color: #d1fae5;
                }

                .metric-card-warning {
                    background: #78350f;
                    color: #fef3c7;
                }

                .metric-card-info {
                    background: #1e3a8a;
                    color: #dbeafe;
                }

                .metric-title {
                    color: #d1d5db;
                }

                .metric-value {
                    color: #f9fafb;
                }

                .time-info {
                    background: #374151;
                    color: #d1d5db;
                }

                .time-info strong {
                    color: #f3f4f6;
                }

                .sensor-section {
                    border-top-color: #374151;
                }

                .sensor-section-title {
                    color: #9ca3af;
                }

                .sensor-item {
                    color: #d1d5db;
                    background: #374151;
                }

                .sensor-item.active {
                    background: #065f46;
                    color: #d1fae5;
                }
            }

            .stPlotlyChart {
                background: rgba(255,255,255,0.1) !important;
            }

            .time-info {
                background: #f3f4f6;
                padding: 8px 12px;
                border-radius: 6px;
                margin: 8px 0;
                font-size: 11px;
                color: #4b5563;
                text-align: center;
            }

            .time-info strong {
                color: #1f2937;
                font-size: 12px;
            }

            .sensor-section {
                margin-top: 12px;
                padding-top: 12px;
                border-top: 1px solid #e5e7eb;
            }

            .sensor-section-title {
                font-size: 11px;
                font-weight: 700;
                color: #6b7280;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                margin-bottom: 6px;
            }

            .sensor-item {
                font-size: 10px;
                color: #374151;
                padding: 3px 8px;
                background: #f9fafb;
                border-radius: 3px;
                margin: 2px 0;
                display: block;
            }

            .sensor-item.active {
                background: #dcfce7;
                color: #166534;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
