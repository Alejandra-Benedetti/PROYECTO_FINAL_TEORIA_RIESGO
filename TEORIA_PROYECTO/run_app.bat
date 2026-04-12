@echo off
echo ========================================
echo   RiskLab USTA - Iniciando aplicacion
echo ========================================
echo.
cd /d c:\Users\aaron\Downloads\TEORIA_PROYECTO\TEORIA_PROYECTO
python -m streamlit run app.py --server.port 8501 --server.headless true
pause
