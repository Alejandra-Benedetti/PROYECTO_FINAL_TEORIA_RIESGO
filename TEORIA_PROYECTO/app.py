# ============================================================
# app.py — RiskLabUSTA Main Application
# ============================================================
# Plataforma Financiera Cuantitativa Consolidada
# Yahoo Finance API Integration (last 2 years)
# 9 Interactive Spheres — No stock search (fixed assets)
# ============================================================

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="RiskLab USTA — Plataforma Financiera Cuantitativa",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Import unified dashboard
from layouts.dashboard import mostrar_dashboard

# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    mostrar_dashboard()
