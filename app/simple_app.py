"""Minimal Streamlit app for quick local testing (lightweight fallback).

This avoids importing heavy ML libraries so you can open a UI quickly.
"""

import streamlit as st

st.set_page_config(page_title="StudyMate (fallback)", layout="wide")

st.title("StudyMate AI — Lightweight Fallback")

st.markdown(
    """
    This is a lightweight fallback app that starts quickly.
    The full application imports heavy ML libraries and may take time.

    Use the uploader below to simulate document upload and basic actions.
    """
)

uploaded = st.file_uploader("Upload a PDF (no processing)", accept_multiple_files=True)

if uploaded:
    st.success(f"{len(uploaded)} file(s) selected — ready for the full app.")
    for f in uploaded:
        st.write(f"- {f.name} ({len(f.getvalue())} bytes)")

if st.button("Open full app (may be slow)"):
    st.info("Run `streamlit run app/main.py` in your terminal to start the full app.")
