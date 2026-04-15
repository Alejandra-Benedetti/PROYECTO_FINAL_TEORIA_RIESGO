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
# 3. INTERPRETACIÓN AUTOMÁTICA (lenguaje humano)
# ─────────────────────────────────────────────────────────────

def interpretar(df: pd.DataFrame, ema_n: int = 20) -> dict:
    """
    Genera interpretación en lenguaje simple y claro.

    Returns:
        dict con claves: tendencia, rsi, macd, resumen, color_general
    """
    ult  = df.iloc[-1]
    prev = df.iloc[-2]
    señales = {}

    # ── Tendencia (precio vs EMA) ────────────────────────────
    precio = float(ult["Close"])
    ema    = float(ult[f"EMA{ema_n}"])
    if precio > ema * 1.02:
        señales["tendencia"] = (
            "📈 El precio viene subiendo",
            "Está por encima de su promedio móvil. La tendencia es positiva.",
            "success",
        )
    elif precio < ema * 0.98:
        señales["tendencia"] = (
            "📉 El precio viene bajando",
            "Está por debajo de su promedio móvil. La tendencia es negativa.",
            "error",
        )
    else:
        señales["tendencia"] = (
            "↔️ El precio está sin dirección clara",
            "Se mueve cerca de su promedio. No hay tendencia definida.",
            "info",
        )

    # ── RSI (¿caro o barato?) ────────────────────────────────
    rsi_val = float(ult["RSI"])
    if rsi_val > 70:
        señales["rsi"] = (
            f"🔴 El precio está muy alto ({rsi_val:.0f}/100)",
            "Puede estar caro. Podría frenarse o bajar pronto.",
            "error",
        )
    elif rsi_val < 30:
        señales["rsi"] = (
            f"🟢 El precio está muy bajo ({rsi_val:.0f}/100)",
            "Puede estar barato. Podría rebotar o subir pronto.",
            "success",
        )
    else:
        señales["rsi"] = (
            f"🟡 El precio está en zona normal ({rsi_val:.0f}/100)",
            "No está ni caro ni barato. Sin señal extrema.",
            "info",
        )

    # ── MACD (¿empieza a subir o caer?) ─────────────────────
    macd_v  = float(ult["MACD"])
    sig_v   = float(ult["Signal"])
    prev_m  = float(prev["MACD"])
    prev_s  = float(prev["Signal"])
    cruce_al = macd_v > sig_v and prev_m <= prev_s
    cruce_ba = macd_v < sig_v and prev_m >= prev_s

    if cruce_al:
        señales["macd"] = (
            "🟢 Señal de inicio de subida",
            "El momentum acaba de volverse positivo. Podría ser una buena entrada.",
            "success",
        )
    elif cruce_ba:
        señales["macd"] = (
            "🔴 Señal de inicio de caída",
            "El momentum acaba de volverse negativo. Precaución.",
            "error",
        )
    elif macd_v > sig_v:
        señales["macd"] = (
            "🟢 El movimiento sigue siendo fuerte",
            "La subida tiene continuidad. El impulso es positivo.",
            "success",
        )
    else:
        señales["macd"] = (
            "🔴 El movimiento sigue siendo débil",
            "La caída tiene continuidad. El impulso es negativo.",
            "error",
        )

    # ── Resumen consolidado ──────────────────────────────────
    alcistas = sum(1 for s in señales.values() if s[2] == "success")
    bajistas = sum(1 for s in señales.values() if s[2] == "error")

    if alcistas >= 2:
        resumen = (
            "La mayoría de señales son positivas.  \n"
            "El activo muestra condiciones favorables para subir.  \n"
            "Podría ser un buen momento para considerar una entrada."
        )
        color = "success"
    elif bajistas >= 2:
        resumen = (
            "La mayoría de señales son negativas.  \n"
            "El activo muestra presión a la baja.  \n"
            "Se recomienda precaución antes de invertir."
        )
        color = "error"
    else:
        resumen = (
            "Las señales están divididas.  \n"
            "No hay una dirección clara en este momento.  \n"
            "Conviene esperar confirmación antes de decidir."
        )
        color = "info"

    señales["resumen"]       = resumen
    señales["color_general"] = color
    return señales


# ─────────────────────────────────────────────────────────────
# 4. GRÁFICOS SIMPLES (uno por idea)
# ─────────────────────────────────────────────────────────────

_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,20,40,0.85)",
    font=dict(family="Inter, sans-serif", color="#e0e0e0"),
    margin=dict(l=10, r=10, t=50, b=10),
)


def fig_precio_ema(df: pd.DataFrame, ticker: str, ema_n: int = 20) -> go.Figure:
    """Gráfico 1 — Precio + EMA. Pregunta: ¿Sube o baja?"""
    precio_actual = float(df["Close"].iloc[-1])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"],
        name="Precio", line=dict(color="#adb5bd", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df[f"EMA{ema_n}"],
        name=f"Tendencia ({ema_n}d)",
        line=dict(color="#FF9800", width=2.5),
    ))
    fig.update_layout(
        title=dict(
            text=f"{ticker} — ¿Sube o baja?  |  Precio actual: ${precio_actual:,.2f}",
            font=dict(size=15),
        ),
        xaxis_title="Fecha",
        yaxis_title="Precio (USD)",
        height=380,
        legend=dict(orientation="h", y=1.06, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=13)),
        hovermode="x unified",
        **_DARK,
    )
    return fig


def fig_rsi_simple(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Gráfico 2 — RSI solo. Pregunta: ¿Está caro o barato?"""
    rsi_actual = float(df["RSI"].iloc[-1])

    if rsi_actual > 70:
        color_rsi = "#EF5350"
        zona = "CARO"
    elif rsi_actual < 30:
        color_rsi = "#26a69a"
        zona = "BARATO"
    else:
        color_rsi = "#E91E63"
        zona = "NORMAL"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"],
        name="RSI", line=dict(color=color_rsi, width=2),
        fill="tozeroy", fillcolor="rgba(233,30,99,0.06)",
    ))
    fig.add_hline(
        y=70,
        line=dict(color="#EF5350", dash="dash", width=1.5),
        annotation_text="Caro (70)",
        annotation_position="top left",
        annotation_font=dict(color="#EF5350", size=12),
    )
    fig.add_hline(
        y=30,
        line=dict(color="#26a69a", dash="dash", width=1.5),
        annotation_text="Barato (30)",
        annotation_position="bottom left",
        annotation_font=dict(color="#26a69a", size=12),
    )
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,83,80,0.08)", line_width=0)
    fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(38,166,154,0.08)", line_width=0)
    fig.update_yaxes(range=[0, 100])
    fig.update_layout(
        title=dict(
            text=f"{ticker} — ¿Está caro o barato?  |  Ahora: {rsi_actual:.0f}/100 ({zona})",
            font=dict(size=15),
        ),
        xaxis_title="Fecha",
        yaxis_title="RSI (0–100)",
        height=300,
        showlegend=False,
        **_DARK,
    )
    return fig


def fig_macd_simple(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Gráfico 3 — MACD sin histograma. Pregunta: ¿Empieza a subir o caer?"""
    ult = df.iloc[-1]
    cruce = "alcista" if float(ult["MACD"]) > float(ult["Signal"]) else "bajista"
    color_titulo = "#26a69a" if cruce == "alcista" else "#EF5350"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD"],
        name="MACD", line=dict(color="#2196F3", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Signal"],
        name="Señal", line=dict(color="#FF9800", width=2, dash="dash"),
    ))
    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.25)", width=1))
    # Sombrear zona donde MACD > Señal (positivo)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD"],
        fill="tonexty",
        fillcolor="rgba(38,166,154,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        showlegend=False,
    ))
    fig.update_layout(
        title=dict(
            text=f"{ticker} — ¿Empieza a subir o caer?  |  Impulso: {cruce}",
            font=dict(size=15),
        ),
        xaxis_title="Fecha",
        yaxis_title="MACD",
        height=300,
        legend=dict(orientation="h", y=1.06, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=13)),
        **_DARK,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 5. FUNCIÓN STREAMLIT — se llama desde dashboard.py
# ─────────────────────────────────────────────────────────────

def contenido_analisis_tecnico():
    """
    Módulo 1 completo renderizado dentro del modal de RiskLab.
    """

    # ── Selector de activo y parámetros ──────────────────────
    col_t, col_p, col_e = st.columns([2, 1, 1])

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

    with col_e:
        ema_n = st.number_input("Días de tendencia (EMA):", min_value=5,
                                max_value=200, value=20, step=5, key="m1_ema")

    btn_analizar = st.button("Analizar", type="primary",
                             use_container_width=True, key="m1_btn")

    # ── Descarga y cálculo ────────────────────────────────────
    cache_key = f"m1_df_{ticker_input}_{periodo_sel}_{int(ema_n)}"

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

        df = calcular_indicadores(df, ema_n=int(ema_n))
        st.session_state[cache_key]  = df
        st.session_state["m1_ticker"]  = ticker_input
        st.session_state["m1_periodo"] = periodo_sel

    df = st.session_state.get(cache_key)
    if df is None:
        st.info("Presiona **Analizar** para cargar los datos.")
        return

    # ── Métricas rápidas (lenguaje simple) ───────────────────
    precio_act = float(df["Close"].iloc[-1])
    precio_ant = float(df["Close"].iloc[-2])
    variacion  = (precio_act - precio_ant) / precio_ant
    rsi_act    = float(df["RSI"].iloc[-1])
    macd_dir   = "↑ Positivo" if float(df["MACD"].iloc[-1]) > float(df["Signal"].iloc[-1]) else "↓ Negativo"

    m1, m2, m3 = st.columns(3)
    m1.metric("Precio actual",    f"${precio_act:,.2f}", f"{variacion:+.2%}")
    m2.metric("¿Caro o barato?",  f"RSI {rsi_act:.0f}/100")
    m3.metric("Impulso (MACD)",   macd_dir)

    st.markdown("---")

    # ── Generar figuras (se reusan en display y reporte) ─────
    _fig_precio = fig_precio_ema(df, ticker_input, ema_n=int(ema_n))
    _fig_rsi    = fig_rsi_simple(df, ticker_input)
    _fig_macd   = fig_macd_simple(df, ticker_input)
    señales     = interpretar(df, ema_n=int(ema_n))

    # ── Gráfico 1: Precio + EMA ───────────────────────────────
    st.markdown("##### Gráfico 1 — ¿Sube o baja?")
    st.caption("La línea naranja es el promedio de los últimos días. Si el precio está encima, la tendencia es positiva.")
    st.plotly_chart(_fig_precio, use_container_width=True, config={"scrollZoom": True})

    # ── Gráfico 2: RSI ────────────────────────────────────────
    st.markdown("##### Gráfico 2 — ¿Está caro o barato?")
    st.caption("Por encima de 70 = puede estar caro (posible caída). Por debajo de 30 = puede estar barato (posible rebote).")
    st.plotly_chart(_fig_rsi, use_container_width=True)

    # ── Gráfico 3: MACD ───────────────────────────────────────
    st.markdown("##### Gráfico 3 — ¿Está empezando a subir o caer?")
    st.caption("Cuando la línea azul cruza por encima de la naranja → el impulso se vuelve positivo. Al contrario → negativo.")
    st.plotly_chart(_fig_macd, use_container_width=True)

    # ── Interpretación humana ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### ¿Qué nos dicen los gráficos?")

    col_a, col_b = st.columns(2)
    items = [
        ("¿Cuál es la tendencia?", "tendencia"),
        ("¿Está caro o barato?",   "rsi"),
        ("¿Tiene fuerza?",         "macd"),
    ]

    for i, (label, key) in enumerate(items):
        col = col_a if i % 2 == 0 else col_b
        titulo, detalle, tipo = señales[key]
        with col:
            fn = {"success": st.success, "error": st.error,
                  "warning": st.warning, "info": st.info}[tipo]
            fn(f"**{titulo}**  \n{detalle}")

    # Diagnóstico final
    st.markdown("##### Conclusión")
    fn_res = {"success": st.success, "error": st.error, "info": st.info}
    fn_res[señales["color_general"]](señales["resumen"])

    # ── Descarga ──────────────────────────────────────────────
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    _metricas = [
        {"label": "Precio actual",    "valor": f"${precio_act:,.2f}",
         "delta": f"{variacion:+.2%}", "delta_tipo": "pos" if variacion > 0 else "neg"},
        {"label": f"Tendencia EMA {ema_n}d",
         "valor": f"${float(df[f'EMA{int(ema_n)}'].iloc[-1]):,.2f}"},
        {"label": "RSI (0–100)",      "valor": f"{rsi_act:.0f}"},
        {"label": "Impulso MACD",     "valor": macd_dir},
    ]
    _interps = [
        {"titulo": t, "detalle": d, "tipo": tp}
        for t, d, tp in [señales["tendencia"], señales["rsi"], señales["macd"]]
    ]
    _interps.append({"titulo": "Conclusión", "detalle": señales["resumen"],
                     "tipo": señales["color_general"]})

    _cols_df = [c for c in [f"EMA{int(ema_n)}", "BB_Upper", "BB_Lower",
                             "RSI", "MACD", "Signal"] if c in df.columns]
    _df_tabla = df[["Close"] + _cols_df].tail(30).round(4).reset_index()
    _df_tabla.columns = [str(c) for c in _df_tabla.columns]

    html_report  = generar_html(
        modulo="Módulo 1 — Análisis Técnico",
        ticker=ticker_input,
        periodo=PERIODOS[periodo_sel],
        metricas=_metricas,
        secciones=[
            {"titulo": "¿Sube o baja?",
             "caption": "La línea naranja es el promedio. Si el precio está encima, la tendencia es positiva.",
             "fig": _fig_precio},
            {"titulo": "¿Está caro o barato? (RSI)",
             "caption": "Encima de 70 = posiblemente caro. Debajo de 30 = posiblemente barato.",
             "fig": _fig_rsi},
            {"titulo": "¿Empieza a subir o caer? (MACD)",
             "caption": "Línea azul sobre naranja = impulso positivo.",
             "fig": _fig_macd},
        ],
        interpretaciones=_interps,
        tablas=[{"titulo": "Indicadores recientes (últimos 30 días)", "df": _df_tabla}],
        resumen=señales["resumen"],
    )
    excel_bytes = generar_excel(
        modulo="Módulo 1 — Análisis Técnico",
        ticker=ticker_input,
        metricas=_metricas,
        tablas=[{"titulo": "Indicadores", "df": _df_tabla}],
        interpretaciones=_interps,
    )
    seccion_descarga(html_report, excel_bytes, ticker_input, "M1_Tecnico")
