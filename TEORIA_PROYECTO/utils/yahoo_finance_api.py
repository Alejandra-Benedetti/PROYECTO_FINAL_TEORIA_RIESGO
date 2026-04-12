# ============================================================
# utils/yahoo_finance_api.py
# RiskLabUSTA — Yahoo Finance API Integration
# ============================================================
# Downloads historical data from Yahoo Finance (yfinance)
# Supports dynamic tickers and configurable periods (1y/2y/5y/10y)
# NO API key required for basic usage
# ============================================================

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


# ============================================================
# FIXED ASSETS (default portfolio — user can override)
# ============================================================
ACTIVOS_FIJOS = {
    "META":    "Meta Platforms Inc.",
    "TSLA":    "Tesla Inc.",
    "NVDA":    "NVIDIA Corporation",
    "GME":     "GameStop Corp.",
    "BTC-USD": "Bitcoin USD",
}

BENCHMARK = "^GSPC"  # S&P 500


# ============================================================
# PERIOD CONFIGURATION
# ============================================================
PERIODOS_DISPONIBLES = {
    "1y":  "1 año",
    "2y":  "2 años",
    "5y":  "5 años",
    "10y": "10 años",
}

_DIAS_POR_PERIODO = {
    "1y":  365,
    "2y":  730,
    "5y":  1825,
    "10y": 3650,
}


# ============================================================
# DATE HELPERS
# ============================================================

def obtener_fechas_por_periodo(periodo="2y"):
    """
    Returns (start_date, end_date) strings for a given period key.

    Args:
        periodo: one of '1y', '2y', '5y', '10y'

    Returns:
        tuple: (fecha_inicio, fecha_fin) in 'YYYY-MM-DD' format
    """
    fecha_fin   = datetime.today()
    dias        = _DIAS_POR_PERIODO.get(periodo, 730)
    fecha_inicio = fecha_fin - timedelta(days=dias)
    return fecha_inicio.strftime('%Y-%m-%d'), fecha_fin.strftime('%Y-%m-%d')


def obtener_fechas_ultimos_dos_anios():
    """
    Backward-compatible wrapper — returns dates for last 2 years.

    Returns:
        tuple: (fecha_inicio, fecha_fin) in 'YYYY-MM-DD' format
    """
    return obtener_fechas_por_periodo("2y")


# ============================================================
# DATA DOWNLOAD FUNCTIONS
# ============================================================

def descargar_datos(tickers=None, periodo="2y", fecha_inicio=None, fecha_fin=None):
    """
    Downloads adjusted close prices from Yahoo Finance.

    Args:
        tickers:       List of ticker symbols (default: ACTIVOS_FIJOS + BENCHMARK)
        periodo:       Period string — '1y', '2y', '5y', '10y' (default: '2y').
                       Ignored when fecha_inicio/fecha_fin are provided explicitly.
        fecha_inicio:  Start date 'YYYY-MM-DD' (overrides periodo)
        fecha_fin:     End date   'YYYY-MM-DD' (overrides periodo)

    Returns:
        pd.DataFrame: Adjusted close prices with datetime index, or None on failure
    """
    if tickers is None:
        tickers = list(ACTIVOS_FIJOS.keys()) + [BENCHMARK]

    if fecha_inicio is None or fecha_fin is None:
        fecha_inicio, fecha_fin = obtener_fechas_por_periodo(periodo)

    try:
        # Always include the benchmark
        todos_tickers = list(dict.fromkeys(list(tickers) + [BENCHMARK]))

        datos = yf.download(
            todos_tickers,
            start=fecha_inicio,
            end=fecha_fin,
            auto_adjust=True,
            progress=False,
        )

        # Extract close prices (handles single-ticker and multi-ticker downloads)
        if isinstance(datos.columns, pd.MultiIndex):
            close = datos["Close"]
        elif "Close" in datos.columns:
            close = datos[["Close"]]
            close.columns = [todos_tickers[0]]
        else:
            close = datos

        # Drop entirely empty columns
        close = close.dropna(axis=1, how="all")

        return close if len(close) >= 30 else None

    except Exception as e:
        print(f"Error descargando datos de Yahoo Finance: {e}")
        return None


def obtener_info_activo(ticker):
    """
    Retrieves fundamental information for a single asset.

    Args:
        ticker: Yahoo Finance symbol (e.g. 'AAPL')

    Returns:
        dict: Asset metadata
    """
    try:
        activo = yf.Ticker(ticker)
        info   = activo.info

        return {
            "nombre":      info.get("longName",             ticker),
            "sector":      info.get("sector",               "No disponible"),
            "industria":   info.get("industry",             "No disponible"),
            "pais":        info.get("country",              "No disponible"),
            "moneda":      info.get("currency",             "USD"),
            "descripcion": info.get("longBusinessSummary",  "No disponible"),
            "market_cap":  info.get("marketCap",            None),
            "website":     info.get("website",              None),
        }
    except Exception as e:
        print(f"Advertencia — no se pudo obtener info de {ticker}: {e}")
        return {
            "nombre":      ticker,
            "sector":      "No disponible",
            "industria":   "No disponible",
            "pais":        "No disponible",
            "moneda":      "USD",
            "descripcion": "No disponible",
            "market_cap":  None,
            "website":     None,
        }


def validar_tickers_multiples(tickers):
    """
    Validates a list of tickers efficiently using a short date-range download.

    Args:
        tickers: list of ticker symbols

    Returns:
        dict: {ticker: bool} — True if the ticker has downloadable price data
    """
    resultados = {t: False for t in tickers}
    if not tickers:
        return resultados

    fecha_fin    = datetime.today()
    fecha_inicio = fecha_fin - timedelta(days=7)

    try:
        test = yf.download(
            list(tickers),
            start=fecha_inicio.strftime('%Y-%m-%d'),
            end=fecha_fin.strftime('%Y-%m-%d'),
            auto_adjust=True,
            progress=False,
        )

        if isinstance(test.columns, pd.MultiIndex):
            close = test["Close"] if "Close" in test.columns.get_level_values(0) else pd.DataFrame()
        elif "Close" in test.columns:
            close = test
        else:
            close = test

        for t in tickers:
            if t in close.columns:
                resultados[t] = bool(close[t].notna().any())

    except Exception:
        pass

    return resultados


def obtener_precios_recientes(ticker, dias=30):
    """
    Retrieves price data for the last N calendar days.

    Args:
        ticker: Yahoo Finance symbol
        dias:   Look-back window in calendar days (default: 30)

    Returns:
        pd.DataFrame or None
    """
    try:
        fecha_fin    = datetime.today()
        fecha_inicio = fecha_fin - timedelta(days=dias)

        datos = yf.download(
            ticker,
            start=fecha_inicio.strftime('%Y-%m-%d'),
            end=fecha_fin.strftime('%Y-%m-%d'),
            auto_adjust=True,
            progress=False,
        )

        return datos if len(datos) > 0 else None

    except Exception as e:
        print(f"Advertencia — precios recientes de {ticker}: {e}")
        return None


# ============================================================
# VALIDATION & HELPERS
# ============================================================

def validar_ticker(ticker):
    """
    Checks whether a single ticker exists on Yahoo Finance.

    Args:
        ticker: Symbol to validate

    Returns:
        bool: True if valid
    """
    try:
        info = yf.Ticker(ticker).info
        return info is not None and len(info) > 0
    except Exception:
        return False


def obtener_todos_datos_proyecto():
    """
    Downloads all project data (fixed assets + benchmark).

    Returns:
        tuple: (datos_cierre, info_activos)
            - datos_cierre:  DataFrame with close prices
            - info_activos:  Dict with metadata per asset
    """
    tickers = list(ACTIVOS_FIJOS.keys())

    datos = descargar_datos(tickers, periodo="2y")

    info = {}
    for ticker in tickers:
        info[ticker] = obtener_info_activo(ticker)

    return datos, info
