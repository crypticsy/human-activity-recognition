"""Theme detection utilities."""

import streamlit as st


def get_theme():
    """Get the current Streamlit theme.

    Returns:
        str: 'dark' or 'light'
    """
    # Try to get theme from query params (Streamlit Cloud)
    try:
        # Check if theme is set in session state
        if 'theme' not in st.session_state:
            # Default to light theme
            st.session_state.theme = 'light'
        return st.session_state.theme
    except:
        return 'light'


def detect_theme_with_js():
    """Inject JavaScript to detect theme and store in session state."""
    theme_script = """
    <script>
        // Function to detect theme
        function detectTheme() {
            const streamlitDoc = window.parent.document;
            const htmlElement = streamlitDoc.documentElement;

            // Check if dark mode is active
            const isDark = htmlElement.getAttribute('data-theme') === 'dark' ||
                          streamlitDoc.body.classList.contains('dark') ||
                          window.matchMedia('(prefers-color-scheme: dark)').matches;

            // Store theme preference
            window.parent.postMessage({
                type: 'streamlit:setComponentValue',
                theme: isDark ? 'dark' : 'light'
            }, '*');
        }

        // Detect on load
        detectTheme();

        // Watch for theme changes
        const observer = new MutationObserver(detectTheme);
        const streamlitDoc = window.parent.document;
        if (streamlitDoc.documentElement) {
            observer.observe(streamlitDoc.documentElement, {
                attributes: true,
                attributeFilter: ['data-theme', 'class']
            });
        }
    </script>
    """
    st.markdown(theme_script, unsafe_allow_html=True)
