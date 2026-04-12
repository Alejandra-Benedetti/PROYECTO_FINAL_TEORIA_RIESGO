# ============================================================
# RiskLabUSTA — Configuración central del proyecto
# ============================================================
# INSTRUCCIONES:
#   1. Copia el archivo .env.example a .env
#   2. Completa tus API keys en .env
#   3. Nunca subas .env a un repositorio público
# ============================================================

import os
from dotenv import load_dotenv
from datetime import datetime, timedelta

load_dotenv()  # Carga variables desde .env si existe

# ------------------------------------------------------------
# API KEYS  (se leen desde .env o variables de entorno)
# ------------------------------------------------------------
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "demo")
FINNHUB_KEY       = os.getenv("FINNHUB_KEY", "")
FRED_KEY          = os.getenv("FRED_KEY", "")     # https://fred.stlouisfed.org/docs/api/api_key.html

# ------------------------------------------------------------
# UNIVERSO DE ACTIVOS  (mínimo 5 según la rúbrica)
# Puedes modificar estos tickers según tu análisis
# ------------------------------------------------------------
ACTIVOS = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corp.",
    "AMZN": "Amazon.com Inc.",
    "JPM":  "JPMorgan Chase & Co.",
    "XOM":  "Exxon Mobil Corp.",
}

BENCHMARK = "^GSPC"          # S&P 500 como índice de referencia
BENCHMARK_NOMBRE = "S&P 500"

# Tasa libre de riesgo — se actualiza vía FRED (DGS3MO = T-bill 3 meses)
SERIE_LIBRE_RIESGO_FRED = "DGS3MO"

# ------------------------------------------------------------
# VENTANA DE TIEMPO
# ------------------------------------------------------------
FECHA_FIN   = datetime.today().strftime("%Y-%m-%d")
FECHA_INICIO = (datetime.today() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")  # 5 años

# ------------------------------------------------------------
# PARÁMETROS DE ANÁLISIS TÉCNICO (Módulo 1)
# ------------------------------------------------------------
PARAMS_TECNICOS = {
    "sma_periodos":  [20, 50, 200],      # Medias móviles simples
    "ema_periodos":  [12, 26],           # Medias móviles exponenciales
    "rsi_periodo":   14,
    "macd_rapida":   12,
    "macd_lenta":    26,
    "macd_signal":   9,
    "bb_periodo":    20,                 # Bollinger Bands
    "bb_std":        2,
    "stoch_k":       14,                 # Estocástico %K
    "stoch_d":       3,                  # Estocástico %D
}

# ------------------------------------------------------------
# PARÁMETROS VaR / CVaR (Módulo 5)
# ------------------------------------------------------------
PARAMS_VAR = {
    "niveles_confianza": [0.95, 0.99],
    "horizonte_dias":    1,
    "n_simulaciones":    10_000,         # Montecarlo
    "ventana_historica": 252,            # 1 año bursátil
}

# ------------------------------------------------------------
# PARÁMETROS MARKOWITZ (Módulo 6)
# ------------------------------------------------------------
PARAMS_MARKOWITZ = {
    "n_portafolios":     10_000,
    "tasa_libre_riesgo": None,           # Se llena dinámicamente desde FRED
    "peso_minimo":       0.02,           # 2% mínimo por activo
    "peso_maximo":       0.40,           # 40% máximo por activo
}

# ------------------------------------------------------------
# RUTAS DE SALIDA
# ------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
