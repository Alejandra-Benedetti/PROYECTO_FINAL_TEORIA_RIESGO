# =============================================================
# modules/modulo_1_tecnico.py
# RiskLab USTA — Módulo 1: Análisis Técnico
# =============================================================
# Indicadores: SMA, EMA, Bollinger, RSI, MACD, Estocástico
# Gráficos:    Plotly 4 filas (velas + subgráficos)
# Panel:       Interpretación automática tipo analista
# =============================================================

import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────
# 1. DESCARGA DE DATOS OHLCV
# ─────────────────────────────────────────────────────────────

PERIODOS = {
    "6mo": "6 meses",
    "1y":  "1 año",
    "2y":  "2 años",
    "5y":  "5 años",
}


def descargar_ohlcv(ticker: str, periodo: str = "1y") -> pd.DataFrame | None:
    """
    Descarga datos OHLCV completos para un ticker.

    Returns:
        DataFrame con columnas Open, High, Low, Close, Volume
        o None si falla la descarga.
    """
    try:
        df = yf.download(
            ticker,
            period=periodo,
            auto_adjust=True,
            progress=False,
        )
        if df is None or df.empty or len(df) < 30:
            return None

        # Aplanar MultiIndex (yfinance >= 0.2.x siempre lo retorna)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")

        # Asegurar columnas estándar
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.dropna(inplace=True)
        return df
    except Exception as e:
        st.error(f"Error descargando {ticker}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# 2. CÁLCULO DE INDICADORES
# ─────────────────────────────────────────────────────────────

def calcular_indicadores(df: pd.DataFrame,
                          sma_n: int = 20,
                          ema_n: int = 20,
                          rsi_n: int = 14,
                          bb_n:  int = 20,
                          bb_k:  float = 2.0,
                          stoch_n: int = 14) -> pd.DataFrame:
    """
    Agrega todos los indicadores técnicos al DataFrame.

    Fórmulas:
      SMA_t  = (1/n) * Σ P_{t-i}
      EMA_t  = α*P_t + (1-α)*EMA_{t-1}   donde α = 2/(n+1)
      Upper  = SMA + k*σ  |  Lower = SMA - k*σ
      RS     = EMA(ganancias) / EMA(pérdidas)
      RSI    = 100 - 100/(1+RS)
      MACD   = EMA_12 - EMA_26
      Signal = EMA_9(MACD)
      %K     = (C - L_n) / (H_n - L_n) * 100
      %D     = SMA_3(%K)
    """
    c = df["Close"].copy()

    # ── SMA ──────────────────────────────────────────────────
    df[f"SMA{sma_n}"] = c.rolling(sma_n).mean()

    # ── EMA ──────────────────────────────────────────────────
    df[f"EMA{ema_n}"] = c.ewm(span=ema_n, adjust=False).mean()

    # ── Bandas de Bollinger ──────────────────────────────────
    sma_bb   = c.rolling(bb_n).mean()
    std_bb   = c.rolling(bb_n).std()
    df["BB_Mid"]   = sma_bb
    df["BB_Upper"] = sma_bb + bb_k * std_bb
    df["BB_Lower"] = sma_bb - bb_k * std_bb
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]

    # ── RSI ──────────────────────────────────────────────────
    delta   = c.diff()
    ganancia = delta.clip(lower=0)
    perdida  = (-delta).clip(lower=0)
    avg_g   = ganancia.ewm(com=rsi_n - 1, adjust=False).mean()
    avg_p   = perdida.ewm(com=rsi_n - 1, adjust=False).mean()
    rs      = avg_g / avg_p.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)

    # ── MACD ─────────────────────────────────────────────────
    ema12        = c.ewm(span=12, adjust=False).mean()
    ema26        = c.ewm(span=26, adjust=False).mean()
    df["MACD"]   = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Hist"]   = df["MACD"] - df["Signal"]

    # ── Estocástico ───────────────────────────────────────────
    low_n  = df["Low"].rolling(stoch_n).min()
    high_n = df["High"].rolling(stoch_n).max()
    df["%K"] = (df["Close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    df["%D"] = df["%K"].rolling(3).mean()

    return df


# ─────────────────────────────────────────────────────────────
# 3. INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

def interpretar(df: pd.DataFrame, sma_n: int = 20, ema_n: int = 20) -> dict:
    """
    Genera señales e interpretación final basada en los indicadores.

    Returns:
        dict con claves: tendencia, rsi, macd, bollinger, estocastico,
                         resumen, color_general
    """
    ult   = df.iloc[-1]
    señales = {}

    # ── Tendencia (EMA vs SMA) ───────────────────────────────
    if ult[f"EMA{ema_n}"] > ult[f"SMA{sma_n}"]:
        señales["tendencia"] = ("📈 Tendencia alcista",
                                "EMA por encima de SMA — momentum positivo.", "success")
    else:
        señales["tendencia"] = ("📉 Tendencia bajista",
                                "EMA por debajo de SMA — presión vendedora.", "warning")

    # ── RSI ──────────────────────────────────────────────────
    rsi_val = ult["RSI"]
    if rsi_val > 70:
        señales["rsi"] = (f"🔴 Sobrecompra (RSI {rsi_val:.1f})",
                          "El activo podría estar sobrevaluado. Posible corrección.", "error")
    elif rsi_val < 30:
        señales["rsi"] = (f"🟢 Sobreventa (RSI {rsi_val:.1f})",
                          "El activo podría estar infravaluado. Posible rebote.", "success")
    else:
        señales["rsi"] = (f"🟡 RSI neutral ({rsi_val:.1f})",
                          "Sin señal extrema de RSI.", "info")

    # ── MACD ─────────────────────────────────────────────────
    if ult["MACD"] > ult["Signal"]:
        señales["macd"] = ("🟢 MACD — Señal de compra",
                           "Línea MACD cruza por encima de la señal.", "success")
    else:
        señales["macd"] = ("🔴 MACD — Señal de venta",
                           "Línea MACD cruza por debajo de la señal.", "error")

    # ── Bollinger ─────────────────────────────────────────────
    precio = ult["Close"]
    if precio > ult["BB_Upper"]:
        señales["bollinger"] = ("🔴 Precio sobre banda superior",
                                "Sobrecompra — el precio está fuera del canal.", "error")
    elif precio < ult["BB_Lower"]:
        señales["bollinger"] = ("🟢 Precio bajo banda inferior",
                                "Sobreventa — el precio está fuera del canal.", "success")
    else:
        señales["bollinger"] = ("🟡 Precio dentro del canal",
                                "Volatilidad normal dentro de las bandas.", "info")

    # ── Estocástico ───────────────────────────────────────────
    k_val = ult["%K"]
    if k_val > 80:
        señales["estocastico"] = (f"🔴 Estocástico sobrecompra (%K {k_val:.1f})",
                                  "Zona de agotamiento alcista.", "error")
    elif k_val < 20:
        señales["estocastico"] = (f"🟢 Estocástico sobreventa (%K {k_val:.1f})",
                                  "Zona de agotamiento bajista.", "success")
    else:
        señales["estocastico"] = (f"🟡 Estocástico neutral (%K {k_val:.1f})",
                                  "Sin señal extrema.", "info")

    # ── Resumen consolidado ───────────────────────────────────
    alcistas = sum(1 for s in señales.values() if s[2] == "success")
    bajistas = sum(1 for s in señales.values() if s[2] == "error")

    if alcistas >= 3:
        resumen = "✅ Sesgo alcista predominante. Los indicadores sugieren continuación de tendencia positiva."
        color   = "success"
    elif bajistas >= 3:
        resumen = "⚠️ Sesgo bajista predominante. Se recomienda cautela ante posible corrección."
        color   = "error"
    else:
        resumen = "↔️ Señales mixtas. No hay una dirección clara; esperar confirmación antes de operar."
        color   = "info"

    señales["resumen"]       = resumen
    señales["color_general"] = color
    return señales


# ─────────────────────────────────────────────────────────────
# 4. GRÁFICO PRINCIPAL (4 FILAS)
# ─────────────────────────────────────────────────────────────

def graficar_tecnico(df: pd.DataFrame, ticker: str,
                     sma_n: int = 20, ema_n: int = 20) -> go.Figure:
    """
    Genera el gráfico interactivo completo con 4 subgráficos.

    Fila 1: Velas japonesas + SMA + EMA + Bollinger
    Fila 2: RSI con zonas 70/30
    Fila 3: MACD + Señal + Histograma
    Fila 4: Estocástico %K y %D con zonas 80/20
    """
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.50, 0.17, 0.17, 0.16],
        subplot_titles=[
            f"{ticker} — Precio con Indicadores",
            "RSI (14)",
            "MACD (12, 26, 9)",
            "Estocástico (14, 3)",
        ],
    )

    # ── Fila 1: Velas ──────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"],
        low=df["Low"],  close=df["Close"],
        name="Precio",
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
        increasing_fillcolor="#26a69a",
        decreasing_fillcolor="#ef5350",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df[f"SMA{sma_n}"],
        name=f"SMA {sma_n}", line=dict(color="#2196F3", width=1.5),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df[f"EMA{ema_n}"],
        name=f"EMA {ema_n}", line=dict(color="#9C27B0", width=1.5),
    ), row=1, col=1)

    # Bollinger — banda rellena
    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Upper"],
        name="BB Superior", line=dict(color="#FF9800", width=1, dash="dot"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Lower"],
        name="BB Inferior",
        line=dict(color="#FF9800", width=1, dash="dot"),
        fill="tonexty",
        fillcolor="rgba(255,152,0,0.08)",
    ), row=1, col=1)

    # ── Fila 2: RSI ────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"],
        name="RSI", line=dict(color="#E91E63", width=1.5),
    ), row=2, col=1)

    for nivel, color in [(70, "rgba(239,83,80,0.35)"), (30, "rgba(38,166,154,0.35)")]:
        fig.add_hline(y=nivel, line=dict(color=color, dash="dash", width=1),
                      row=2, col=1)

    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,83,80,0.07)",
                  line_width=0, row=2, col=1)
    fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(38,166,154,0.07)",
                  line_width=0, row=2, col=1)

    # ── Fila 3: MACD ───────────────────────────────────────
    colores_hist = [
        "#26a69a" if v >= 0 else "#ef5350" for v in df["Hist"].fillna(0)
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Hist"],
        name="Histograma", marker_color=colores_hist, opacity=0.7,
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD"],
        name="MACD", line=dict(color="#2196F3", width=1.5),
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Signal"],
        name="Señal", line=dict(color="#FF9800", width=1.5),
    ), row=3, col=1)

    # ── Fila 4: Estocástico ────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["%K"],
        name="%K", line=dict(color="#00BCD4", width=1.5),
    ), row=4, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["%D"],
        name="%D", line=dict(color="#FF5722", width=1.5, dash="dot"),
    ), row=4, col=1)

    for nivel, color in [(80, "rgba(239,83,80,0.35)"), (20, "rgba(38,166,154,0.35)")]:
        fig.add_hline(y=nivel, line=dict(color=color, dash="dash", width=1),
                      row=4, col=1)

    fig.add_hrect(y0=80, y1=100, fillcolor="rgba(239,83,80,0.07)",
                  line_width=0, row=4, col=1)
    fig.add_hrect(y0=0,  y1=20,  fillcolor="rgba(38,166,154,0.07)",
                  line_width=0, row=4, col=1)

    # ── Layout general ─────────────────────────────────────
    fig.update_layout(
        height=900,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,20,40,0.8)",
        font=dict(family="Inter, sans-serif", color="#e0e0e0"),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01,
            xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0.3)",
        ),
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="x unified",
    )

    # Ejes Y con grid sutil
    for i in range(1, 5):
        fig.update_yaxes(
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.1)",
            row=i, col=1,
        )
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=4, col=1)
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.04)")

    return fig


# ─────────────────────────────────────────────────────────────
# 5. FUNCIÓN STREAMLIT — se llama desde dashboard.py
# ─────────────────────────────────────────────────────────────

def contenido_analisis_tecnico():
    """
    Módulo 1 completo renderizado dentro del modal de RiskLab.
    """

    # ── Selector de activo y parámetros ──────────────────────
    col_t, col_p, col_s, col_e = st.columns([2, 1, 1, 1])

    with col_t:
        ticker_input = st.text_input(
            "Ticker:",
            value=st.session_state.get("m1_ticker", "AAPL"),
            placeholder="Ej: AAPL, TSLA, BTC-USD",
            key="m1_ticker_input",
        ).strip().upper()

    with col_p:
        periodo_sel = st.selectbox(
            "Periodo:",
            options=list(PERIODOS.keys()),
            index=list(PERIODOS.keys()).index(
                st.session_state.get("m1_periodo", "1y")
            ),
            format_func=lambda k: PERIODOS[k],
            key="m1_periodo_sel",
        )

    with col_s:
        sma_n = st.number_input("SMA períodos:", min_value=5,
                                max_value=200, value=20, step=5, key="m1_sma")

    with col_e:
        ema_n = st.number_input("EMA períodos:", min_value=5,
                                max_value=200, value=20, step=5, key="m1_ema")

    btn_analizar = st.button("Analizar", type="primary",
                             use_container_width=True, key="m1_btn")

    # ── Descarga y cálculo ────────────────────────────────────
    cache_key = f"m1_df_{ticker_input}_{periodo_sel}"

    if btn_analizar or cache_key not in st.session_state:
        if not ticker_input:
            st.warning("Ingresa un ticker válido.")
            return

        with st.spinner(f"Descargando datos de {ticker_input}..."):
            df = descargar_ohlcv(ticker_input, periodo_sel)

        if df is None:
            st.error(f"No se pudieron obtener datos para **{ticker_input}**. "
                     "Verifica el símbolo y tu conexión.")
            return

        df = calcular_indicadores(df, sma_n=int(sma_n), ema_n=int(ema_n))
        st.session_state[cache_key]  = df
        st.session_state["m1_ticker"]  = ticker_input
        st.session_state["m1_periodo"] = periodo_sel

    df = st.session_state.get(cache_key)
    if df is None:
        st.info("Presiona **Analizar** para cargar los datos.")
        return

    # ── Métricas rápidas ──────────────────────────────────────
    precio_act = float(df["Close"].iloc[-1])
    precio_ant = float(df["Close"].iloc[-2])
    variacion  = (precio_act - precio_ant) / precio_ant
    vol_20     = float(df["Close"].pct_change().rolling(20).std().iloc[-1]) * np.sqrt(252)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precio",   f"${precio_act:,.2f}", f"{variacion:+.2%}")
    m2.metric("RSI (14)", f"{df['RSI'].iloc[-1]:.1f}")
    m3.metric("MACD",     f"{df['MACD'].iloc[-1]:+.4f}")
    m4.metric("%K Est.",  f"{df['%K'].iloc[-1]:.1f}")
    m5.metric("Vol. anual", f"{vol_20:.1%}")

    # ── Gráfico ───────────────────────────────────────────────
    fig = graficar_tecnico(df, ticker_input, sma_n=int(sma_n), ema_n=int(ema_n))
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})

    # ── Panel de interpretación ───────────────────────────────
    st.markdown("---")
    st.markdown("#### Interpretación Automática")

    señales = interpretar(df, sma_n=int(sma_n), ema_n=int(ema_n))

    col_a, col_b = st.columns(2)
    items = [
        ("Tendencia",    "tendencia"),
        ("RSI",          "rsi"),
        ("MACD",         "macd"),
        ("Bollinger",    "bollinger"),
        ("Estocástico",  "estocastico"),
    ]

    for i, (label, key) in enumerate(items):
        col = col_a if i % 2 == 0 else col_b
        titulo, detalle, tipo = señales[key]
        with col:
            fn = {"success": st.success, "error": st.error,
                  "warning": st.warning, "info": st.info}[tipo]
            fn(f"**{titulo}**  \n{detalle}")

    # Resumen final
    st.markdown("##### Diagnóstico consolidado")
    fn_res = {"success": st.success, "error": st.error, "info": st.info}
    fn_res[señales["color_general"]](señales["resumen"])
