# =============================================================
# modules/modulo_7_senales.py
# RiskLab USTA — Módulo 7: Señales de Trading
# =============================================================
# 5 indicadores → señales individuales → semáforo consolidado
# Histórico de señales, umbrales configurables
# Dashboard multi-activo tipo tarjeta
# =============================================================

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────

PERIODOS  = {"3mo":"3 meses","6mo":"6 meses","1y":"1 año","2y":"2 años"}
COMPRA    =  1
VENTA     = -1
NEUTRAL   =  0
_LABELS   = {COMPRA:"🟢 COMPRA", NEUTRAL:"🟡 NEUTRO", VENTA:"🔴 VENTA"}
_TIPOS    = {COMPRA:"success",   NEUTRAL:"info",      VENTA:"error"}
_COLORES  = {COMPRA:"#26a69a",   NEUTRAL:"#FDD835",   VENTA:"#EF5350"}

_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,20,40,0.85)",
    font=dict(family="Inter, sans-serif", color="#e0e0e0"),
    margin=dict(l=10, r=10, t=45, b=10),
)

# ─────────────────────────────────────────────────────────────
# 1. DESCARGA DE DATOS OHLCV
# ─────────────────────────────────────────────────────────────

def descargar_ohlcv(ticker: str, periodo: str) -> pd.DataFrame | None:
    try:
        df = yf.download(ticker, period=periodo,
                         auto_adjust=True, progress=False)
        if df is None or df.empty or len(df) < 60:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")
        df = df[["Open","High","Low","Close","Volume"]].copy().dropna()
        return df
    except Exception as e:
        st.error(f"Error descargando {ticker}: {e}")
        return None

# ─────────────────────────────────────────────────────────────
# 2. CÁLCULO DE INDICADORES
# ─────────────────────────────────────────────────────────────

def calcular_indicadores(df: pd.DataFrame,
                          sma_corta: int = 20, sma_larga: int = 50,
                          rsi_n: int = 14, bb_k: float = 2.0,
                          stoch_n: int = 14) -> pd.DataFrame:
    """
    Calcula todos los indicadores necesarios para generar señales.

    Fórmulas:
      SMA_t  = (1/n) Σ Close_{t-i}
      EMA    = α·P + (1-α)·EMA_{t-1}
      MACD   = EMA12 - EMA26  |  Señal = EMA9(MACD)
      RSI    = 100 - 100/(1 + EMA(ganancias)/EMA(pérdidas))
      BB     = SMA ± k·σ
      %K     = (C - Low_n) / (High_n - Low_n) × 100
      %D     = SMA3(%K)
    """
    c = df["Close"].copy()

    # SMA cruce
    df[f"SMA{sma_corta}"] = c.rolling(sma_corta).mean()
    df[f"SMA{sma_larga}"] = c.rolling(sma_larga).mean()

    # MACD
    ema12          = c.ewm(span=12, adjust=False).mean()
    ema26          = c.ewm(span=26, adjust=False).mean()
    df["MACD"]     = ema12 - ema26
    df["Signal"]   = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Hist"]     = df["MACD"] - df["Signal"]

    # RSI (método Wilder)
    delta  = c.diff()
    g      = delta.clip(lower=0)
    l      = (-delta).clip(lower=0)
    avg_g  = g.ewm(com=rsi_n - 1, adjust=False).mean()
    avg_l  = l.ewm(com=rsi_n - 1, adjust=False).mean()
    df["RSI"] = 100 - 100 / (1 + avg_g / avg_l.replace(0, np.nan))

    # Bollinger
    sma_bb       = c.rolling(20).mean()
    std_bb       = c.rolling(20).std()
    df["BB_Mid"] = sma_bb
    df["BB_Up"]  = sma_bb + bb_k * std_bb
    df["BB_Low"] = sma_bb - bb_k * std_bb

    # Estocástico
    lo_n       = df["Low"].rolling(stoch_n).min()
    hi_n       = df["High"].rolling(stoch_n).max()
    df["%K"]   = (c - lo_n) / (hi_n - lo_n).replace(0, np.nan) * 100
    df["%D"]   = df["%K"].rolling(3).mean()

    return df

# ─────────────────────────────────────────────────────────────
# 3. GENERACIÓN DE SEÑALES
# ─────────────────────────────────────────────────────────────

def señales_actuales(df: pd.DataFrame, sma_corta: int = 20,
                      sma_larga: int = 50, rsi_sobre: int = 70,
                      rsi_infra: int = 30) -> dict:
    """
    Genera señales para la última vela disponible.

    Reglas:
      MACD:       cruce MACD > señal → COMPRA
      RSI:        RSI < infra → COMPRA  |  RSI > sobre → VENTA
      Bollinger:  precio < BB_Low → COMPRA  |  precio > BB_Up → VENTA
      Cruce SMA:  Golden Cross → COMPRA  |  Death Cross → VENTA
      Estocástico:%K cruce ↑ %D en zona < 20 → COMPRA, zona > 80 → VENTA

    Returns:
        dict con señal por indicador (-1, 0, 1) + valor actual
    """
    ult  = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else ult

    señales = {}

    # ── MACD ──────────────────────────────────────────────────
    if ult["MACD"] > ult["Signal"] and prev["MACD"] <= prev["Signal"]:
        señales["MACD"] = (COMPRA, f"Cruce alcista: {ult['MACD']:.4f} > {ult['Signal']:.4f}")
    elif ult["MACD"] < ult["Signal"] and prev["MACD"] >= prev["Signal"]:
        señales["MACD"] = (VENTA,  f"Cruce bajista: {ult['MACD']:.4f} < {ult['Signal']:.4f}")
    elif ult["MACD"] > ult["Signal"]:
        señales["MACD"] = (COMPRA, f"MACD sobre señal ({ult['MACD']:.4f})")
    else:
        señales["MACD"] = (VENTA,  f"MACD bajo señal ({ult['MACD']:.4f})")

    # ── RSI ───────────────────────────────────────────────────
    rsi_val = float(ult["RSI"])
    if rsi_val < rsi_infra:
        señales["RSI"] = (COMPRA, f"Sobreventa: RSI = {rsi_val:.1f} < {rsi_infra}")
    elif rsi_val > rsi_sobre:
        señales["RSI"] = (VENTA,  f"Sobrecompra: RSI = {rsi_val:.1f} > {rsi_sobre}")
    else:
        señales["RSI"] = (NEUTRAL, f"RSI neutral: {rsi_val:.1f}")

    # ── Bollinger ─────────────────────────────────────────────
    precio = float(ult["Close"])
    if precio < float(ult["BB_Low"]):
        señales["Bollinger"] = (COMPRA, f"Precio bajo banda inferior (${precio:.2f} < ${ult['BB_Low']:.2f})")
    elif precio > float(ult["BB_Up"]):
        señales["Bollinger"] = (VENTA,  f"Precio sobre banda superior (${precio:.2f} > ${ult['BB_Up']:.2f})")
    else:
        señales["Bollinger"] = (NEUTRAL, f"Precio dentro del canal (${precio:.2f})")

    # ── Cruce de medias ───────────────────────────────────────
    sma_c  = float(ult[f"SMA{sma_corta}"])
    sma_l  = float(ult[f"SMA{sma_larga}"])
    prev_c = float(prev[f"SMA{sma_corta}"])
    prev_l = float(prev[f"SMA{sma_larga}"])

    if sma_c > sma_l and prev_c <= prev_l:
        señales["Cruce SMA"] = (COMPRA, f"Golden Cross: SMA{sma_corta} cruza ↑ SMA{sma_larga}")
    elif sma_c < sma_l and prev_c >= prev_l:
        señales["Cruce SMA"] = (VENTA,  f"Death Cross: SMA{sma_corta} cruza ↓ SMA{sma_larga}")
    elif sma_c > sma_l:
        señales["Cruce SMA"] = (COMPRA, f"SMA{sma_corta} > SMA{sma_larga} (alcista)")
    else:
        señales["Cruce SMA"] = (VENTA,  f"SMA{sma_corta} < SMA{sma_larga} (bajista)")

    # ── Estocástico ───────────────────────────────────────────
    k = float(ult["%K"])
    d = float(ult["%D"])
    pk = float(prev["%K"])
    pd_ = float(prev["%D"])

    if k > d and pk <= pd_ and k < 20:
        señales["Estocástico"] = (COMPRA, f"%K cruza ↑ %D en sobreventa ({k:.1f})")
    elif k < d and pk >= pd_ and k > 80:
        señales["Estocástico"] = (VENTA,  f"%K cruza ↓ %D en sobrecompra ({k:.1f})")
    elif k < 20:
        señales["Estocástico"] = (COMPRA, f"Zona sobreventa (%K={k:.1f})")
    elif k > 80:
        señales["Estocástico"] = (VENTA,  f"Zona sobrecompra (%K={k:.1f})")
    else:
        señales["Estocástico"] = (NEUTRAL, f"Estocástico neutral (%K={k:.1f})")

    return señales


def decision_final(señales: dict) -> tuple:
    """
    Sistema de puntos: Compra=+1, Venta=-1, Neutral=0.

    Score:
        +3 o más → COMPRA fuerte
        -3 o menos → VENTA fuerte
        Entre → NEUTRAL / esperar

    Returns:
        (señal_int, n_compra, n_venta, n_neutral, puntaje)
    """
    vals    = [v[0] for v in señales.values()]
    n_c     = vals.count(COMPRA)
    n_v     = vals.count(VENTA)
    n_n     = vals.count(NEUTRAL)
    puntaje = n_c - n_v   # rango: -5 a +5

    if puntaje >= 3:
        return COMPRA,  n_c, n_v, n_n, puntaje
    elif puntaje <= -3:
        return VENTA,   n_c, n_v, n_n, puntaje
    else:
        return NEUTRAL, n_c, n_v, n_n, puntaje

# ─────────────────────────────────────────────────────────────
# 4. HISTÓRICO DE SEÑALES
# ─────────────────────────────────────────────────────────────

def historial_señales(df: pd.DataFrame, sma_corta: int = 20,
                       sma_larga: int = 50, rsi_sobre: int = 70,
                       rsi_infra: int = 30) -> pd.Series:
    """
    Calcula la señal consolidada para cada día histórico.
    Retorna Serie con valores COMPRA(1), NEUTRAL(0), VENTA(-1).
    """
    señales_hist = []
    for i in range(max(sma_larga, 26, 50), len(df)):
        sub = df.iloc[:i + 1]
        s   = señales_actuales(sub, sma_corta, sma_larga, rsi_sobre, rsi_infra)
        dec, *_ = decision_final(s)
        señales_hist.append(dec)

    idx = df.index[max(sma_larga, 26, 50):]
    return pd.Series(señales_hist, index=idx, name="señal")

# ─────────────────────────────────────────────────────────────
# 5. GRÁFICOS
# ─────────────────────────────────────────────────────────────

def fig_precio_señales(df: pd.DataFrame, hist: pd.Series,
                        ticker: str, sma_corta: int, sma_larga: int) -> go.Figure:
    """Precio + SMAs + marcadores de señal histórica."""
    fig = go.Figure()
    precio_actual = float(df["Close"].iloc[-1])

    # Precio
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"],
        name="Precio", line=dict(color="#adb5bd", width=1.8),
    ))
    # SMAs
    fig.add_trace(go.Scatter(
        x=df.index, y=df[f"SMA{sma_corta}"],
        name=f"SMA {sma_corta}d", line=dict(color="#2196F3", width=1.6, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df[f"SMA{sma_larga}"],
        name=f"SMA {sma_larga}d", line=dict(color="#FF9800", width=1.6, dash="dot"),
    ))
    # Señales históricas — triángulos más visibles
    for val, sym, color, label in [
        (COMPRA, "triangle-up",   "#26a69a", "🟢 Compra"),
        (VENTA,  "triangle-down", "#EF5350", "🔴 Venta"),
    ]:
        mask = hist == val
        if mask.any():
            fig.add_trace(go.Scatter(
                x=hist[mask].index,
                y=df.loc[hist[mask].index, "Close"],
                mode="markers",
                name=label,
                marker=dict(color=color, size=10, symbol=sym,
                            line=dict(color="white", width=0.8)),
            ))

    fig.update_layout(
        title=dict(
            text=f"{ticker} — Precio + Señales Históricas  |  Último: ${precio_actual:,.2f}",
            font=dict(size=15),
        ),
        xaxis_title="Fecha",
        yaxis_title="Precio (USD)",
        height=430,
        legend=dict(orientation="h", y=1.06, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=13)),
        **_DARK,
    )
    return fig


def fig_semaforo_gauge(señal: int, ticker: str) -> go.Figure:
    """Gauge tipo semáforo con la decisión final."""
    color     = _COLORES[señal]
    label     = _LABELS[señal]
    val_gauge = {COMPRA: 85, NEUTRAL: 50, VENTA: 15}[señal]

    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=val_gauge,
        domain={"x": [0, 1], "y": [0, 1]},
        title={
            "text": f"<b>{ticker}</b><br>{label}",
            "font": {"size": 20, "color": "#e0e0e0"},
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickvals": [15, 50, 85],
                "ticktext": ["VENTA", "NEUTRO", "COMPRA"],
                "tickfont": {"size": 13, "color": "#e0e0e0"},
            },
            "bar":    {"color": color, "thickness": 0.45},
            "bgcolor": "rgba(15,20,40,0.5)",
            "steps": [
                {"range": [0, 33],   "color": "rgba(239,83,80,0.30)"},
                {"range": [33, 67],  "color": "rgba(253,216,53,0.25)"},
                {"range": [67, 100], "color": "rgba(38,166,154,0.30)"},
            ],
        },
    ))
    fig.update_layout(
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        margin=dict(l=20, r=20, t=65, b=20),
    )
    return fig


def fig_indicadores_bar(señales: dict) -> go.Figure:
    """Barras horizontales de señal por indicador."""
    nombres = list(señales.keys())
    valores = [s[0] for s in señales.values()]
    colores = [_COLORES[v] for v in valores]
    # Texto completo legible: emoji + palabra
    labels  = [_LABELS[v] for v in valores]

    fig = go.Figure(go.Bar(
        y=nombres, x=valores,
        orientation="h",
        marker_color=colores, opacity=0.90,
        text=labels, textposition="auto",
        textfont=dict(size=13, color="white"),
        width=0.55,
    ))
    fig.add_vline(x=0, line=dict(color="rgba(255,255,255,0.45)", width=1.5))
    fig.update_layout(
        title=dict(text="Señales por Indicador", font=dict(size=15)),
        xaxis=dict(
            tickvals=[-1, 0, 1],
            ticktext=["VENTA", "NEUTRO", "COMPRA"],
            range=[-1.6, 1.6],
            tickfont=dict(size=13),
            showgrid=False,
        ),
        yaxis=dict(tickfont=dict(size=13)),
        height=290, **_DARK,
    )
    return fig


def fig_macd_rsi(df: pd.DataFrame) -> go.Figure:
    """MACD + RSI en subgráficos con zonas coloreadas."""
    rsi_actual  = float(df["RSI"].iloc[-1])
    macd_actual = float(df["MACD"].iloc[-1])

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=[
            f"MACD (12 / 26 / 9)  |  Actual: {macd_actual:.4f}",
            f"RSI (14)  |  Actual: {rsi_actual:.1f}",
        ],
        row_heights=[0.5, 0.5],
    )

    # ── MACD ─────────────────────────────────────────────────────
    colores_hist = ["#26a69a" if v >= 0 else "#EF5350"
                    for v in df["Hist"].fillna(0)]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Hist"],
        name="Histograma", marker_color=colores_hist, opacity=0.65,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD"],
        name="MACD", line=dict(color="#2196F3", width=1.8),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Signal"],
        name="Señal", line=dict(color="#FF9800", width=1.8, dash="dash"),
    ), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.3)", width=1),
                  row=1, col=1)

    # ── RSI ──────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"],
        name="RSI", line=dict(color="#E91E63", width=1.8),
    ), row=2, col=1)
    fig.add_hline(
        y=70,
        line=dict(color="#EF5350", dash="dash", width=1.3),
        annotation_text="Sobrecompra (70)",
        annotation_position="top left",
        annotation_font=dict(color="#EF5350", size=11),
        row=2, col=1,
    )
    fig.add_hline(
        y=30,
        line=dict(color="#26a69a", dash="dash", width=1.3),
        annotation_text="Sobreventa (30)",
        annotation_position="bottom left",
        annotation_font=dict(color="#26a69a", size=11),
        row=2, col=1,
    )
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,83,80,0.09)",
                  line_width=0, row=2, col=1)
    fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(38,166,154,0.09)",
                  line_width=0, row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)

    fig.update_layout(
        height=430,
        legend=dict(orientation="h", y=1.04, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12)),
        **_DARK,
    )
    return fig

# ─────────────────────────────────────────────────────────────
# 6. INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

def interpretar(ticker: str, señal_final: int,
                señales: dict, n_c: int, n_v: int, n_n: int,
                puntaje: int = 0) -> str:
    """Genera texto interpretativo en lenguaje humano con bullets."""
    líneas = []

    if señal_final == COMPRA:
        líneas.append(f"**{ticker}** muestra varias señales positivas (score: +{puntaje}/5).")
        líneas.append("")
        if señales.get("RSI", (NEUTRAL,))[0] == COMPRA:
            líneas.append("✔ El precio está en zona baja — puede estar barato")
        if señales.get("MACD", (NEUTRAL,))[0] == COMPRA:
            líneas.append("✔ El impulso se está volviendo positivo")
        if señales.get("Cruce SMA", (NEUTRAL,))[0] == COMPRA:
            líneas.append("✔ La tendencia de largo plazo es alcista")
        if señales.get("Bollinger", (NEUTRAL,))[0] == COMPRA:
            líneas.append("✔ El precio rebotó desde zona de sobreventa")
        if señales.get("Estocástico", (NEUTRAL,))[0] == COMPRA:
            líneas.append("✔ Señales de subida en el corto plazo")
        líneas.append("")
        líneas.append("**Podría ser un buen momento para considerar una entrada.**  \n"
                       "Recuerda siempre usar límite de pérdida.")

    elif señal_final == VENTA:
        líneas.append(f"**{ticker}** muestra varias señales negativas (score: {puntaje}/5).")
        líneas.append("")
        if señales.get("RSI", (NEUTRAL,))[0] == VENTA:
            líneas.append("✘ El precio está en zona alta — puede estar caro")
        if señales.get("MACD", (NEUTRAL,))[0] == VENTA:
            líneas.append("✘ El impulso se está volviendo negativo")
        if señales.get("Cruce SMA", (NEUTRAL,))[0] == VENTA:
            líneas.append("✘ La tendencia de largo plazo es bajista")
        if señales.get("Bollinger", (NEUTRAL,))[0] == VENTA:
            líneas.append("✘ El precio llegó a zona de sobrecompra")
        if señales.get("Estocástico", (NEUTRAL,))[0] == VENTA:
            líneas.append("✘ Señales de caída en el corto plazo")
        líneas.append("")
        líneas.append("**Se recomienda precaución.**  \n"
                       "Podría ser momento de esperar o reducir exposición.")

    else:
        líneas.append(f"**{ticker}** no muestra una dirección clara (score: {puntaje:+}/5).")
        líneas.append("")
        líneas.append(f"• {n_c} señal(es) de subida")
        líneas.append(f"• {n_v} señal(es) de bajada")
        líneas.append(f"• {n_n} señal(es) neutral(es)")
        líneas.append("")
        líneas.append("**Conviene esperar una señal más clara antes de decidir.**")

    return "  \n".join(líneas)

# ─────────────────────────────────────────────────────────────
# 7. FUNCIÓN STREAMLIT
# ─────────────────────────────────────────────────────────────

def contenido_senales():
    """Módulo 7 completo renderizado dentro del modal de RiskLab."""

    # ── Parámetros configurables ──────────────────────────────
    with st.expander("⚙️ Configurar umbrales", expanded=False):
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        with col_p1:
            rsi_sobre = st.number_input("RSI sobrecompra:", 60, 85, 70, key="m7_rsi_sob")
            rsi_infra = st.number_input("RSI sobreventa:",  15, 40, 30, key="m7_rsi_inf")
        with col_p2:
            sma_corta = st.number_input("SMA corta:",  5, 50,  20, step=5, key="m7_sma_c")
            sma_larga = st.number_input("SMA larga:", 20, 200, 50, step=5, key="m7_sma_l")
        with col_p3:
            periodo_sel = st.selectbox(
                "Periodo:", options=list(PERIODOS.keys()),
                index=list(PERIODOS.keys()).index(
                    st.session_state.get("m7_periodo", "1y")
                ),
                format_func=lambda k: PERIODOS[k], key="m7_periodo",
            )
        with col_p4:
            bb_k = st.number_input("Bollinger σ:", 1.0, 3.0, 2.0, step=0.5, key="m7_bbk")

    # ── Tickers ───────────────────────────────────────────────
    raw = st.text_input(
        "Tickers a analizar (separados por coma):",
        value=st.session_state.get("m7_tickers", "AAPL, TSLA, NVDA"),
        placeholder="Ej: AAPL, TSLA, NVDA, BTC-USD",
        key="m7_tickers_input",
    )
    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    if not tickers:
        st.warning("Ingresa al menos un ticker.")
        return

    btn = st.button("Generar Señales", type="primary",
                    use_container_width=True, key="m7_btn")

    cfg_key = f"{int(sma_corta)}_{int(sma_larga)}_{int(rsi_sobre)}_{int(rsi_infra)}_{float(bb_k)}_{periodo_sel}"
    cache_key = f"m7_{'-'.join(sorted(tickers))}_{cfg_key}"

    if btn or cache_key not in st.session_state:
        resultados = {}
        prog = st.progress(0, text="Analizando...")
        for i, tk in enumerate(tickers):
            prog.progress(int((i + 1) / len(tickers) * 80),
                          text=f"Calculando {tk}...")
            df = descargar_ohlcv(tk, periodo_sel)
            if df is None:
                st.warning(f"Sin datos para {tk}, se omite.")
                continue
            df = calcular_indicadores(df, int(sma_corta), int(sma_larga),
                                       int(rsi_sobre), int(rsi_infra), 14)
            sñ = señales_actuales(df, int(sma_corta), int(sma_larga),
                                   int(rsi_sobre), int(rsi_infra))
            dec, n_c, n_v, n_n, puntaje = decision_final(sñ)
            hist = historial_señales(df, int(sma_corta), int(sma_larga),
                                      int(rsi_sobre), int(rsi_infra))
            resultados[tk] = {
                "df": df, "señales": sñ, "decision": dec,
                "n_c": n_c, "n_v": n_v, "n_n": n_n,
                "puntaje": puntaje, "hist": hist,
            }
        prog.progress(100, text="Listo.")
        prog.empty()
        if not resultados:
            st.error("No se pudo analizar ningún ticker.")
            return
        st.session_state[cache_key] = resultados
        st.session_state["m7_tickers"]  = raw

    resultados = st.session_state.get(cache_key)
    if not resultados:
        st.info("Presiona **Generar Señales** para iniciar.")
        return

    # ── Resumen general (tarjetas mejoradas) ─────────────────
    st.markdown("---")
    st.markdown("#### Resumen — Sistema de Señales")

    cols_cards = st.columns(min(len(resultados), 4))
    for i, (tk, res) in enumerate(resultados.items()):
        with cols_cards[i % len(cols_cards)]:
            dec     = res["decision"]
            puntaje = res["puntaje"]
            sñ      = res["señales"]
            color_bg = {"success":"#064e3b","error":"#7f1d1d","info":"#1e3a5f"}[_TIPOS[dec]]

            # Bullets de razones
            razones = []
            if sñ.get("RSI",      (NEUTRAL,))[0] == COMPRA: razones.append("✔ Precio en zona baja")
            if sñ.get("MACD",     (NEUTRAL,))[0] == COMPRA: razones.append("✔ Impulso positivo")
            if sñ.get("Cruce SMA",(NEUTRAL,))[0] == COMPRA: razones.append("✔ Tendencia alcista")
            if sñ.get("RSI",      (NEUTRAL,))[0] == VENTA:  razones.append("✘ Precio en zona alta")
            if sñ.get("MACD",     (NEUTRAL,))[0] == VENTA:  razones.append("✘ Impulso negativo")
            if sñ.get("Cruce SMA",(NEUTRAL,))[0] == VENTA:  razones.append("✘ Tendencia bajista")
            razones_html = "".join(
                f"<div style='font-size:0.78rem;color:#d1d5db;text-align:left;'>{r}</div>"
                for r in razones[:3]
            )
            recom = {COMPRA:"Podría ser buen momento",
                     VENTA: "Se recomienda precaución",
                     NEUTRAL:"Esperar señal más clara"}[dec]

            st.markdown(
                f"<div style='background:{color_bg};border-radius:14px;padding:16px;'>"
                f"<div style='font-size:1.2rem;font-weight:700;color:#fff;text-align:center;'>{tk}</div>"
                f"<div style='font-size:2rem;text-align:center;margin:6px 0;'>{_LABELS[dec].split()[0]}</div>"
                f"<div style='font-size:1rem;color:#e5e7eb;text-align:center;font-weight:600;'>"
                f"{_LABELS[dec].split(None,1)[1]}</div>"
                f"<div style='font-size:0.8rem;color:#9ca3af;text-align:center;margin:4px 0;'>"
                f"Score: {puntaje:+}/5</div>"
                f"{razones_html}"
                f"<div style='font-size:0.78rem;color:#fbbf24;margin-top:8px;text-align:center;'>"
                f"👉 {recom}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Detalle por activo ────────────────────────────────────
    st.markdown("---")
    activo_sel = st.selectbox(
        "Ver detalle de:", options=list(resultados.keys()),
        key="m7_activo_sel",
    )
    res = resultados[activo_sel]
    df, sñ, dec = res["df"], res["señales"], res["decision"]
    hist = res["hist"]

    # ── Generar figuras ───────────────────────────────────────
    _fig_gauge  = fig_semaforo_gauge(dec, activo_sel)
    _fig_bars   = fig_indicadores_bar(sñ)
    _fig_precio = fig_precio_señales(df, hist, activo_sel,
                                     int(sma_corta), int(sma_larga))
    _fig_macd   = fig_macd_rsi(df)
    _texto_interp = interpretar(activo_sel, dec, sñ,
                                res["n_c"], res["n_v"], res["n_n"],
                                puntaje=res["puntaje"])

    # Gauge + barras señal
    col_g, col_b = st.columns([1, 1])
    with col_g:
        st.plotly_chart(_fig_gauge, use_container_width=True)
    with col_b:
        st.plotly_chart(_fig_bars, use_container_width=True)

    # Tabla de señales individuales
    filas_señales = []
    for ind, (val, detalle) in sñ.items():
        filas_señales.append({
            "Indicador": ind,
            "Señal":     _LABELS[val],
            "Detalle":   detalle,
        })
    _df_señales = pd.DataFrame(filas_señales)
    st.dataframe(_df_señales, use_container_width=True, hide_index=True)

    # Precio + señales históricas
    st.plotly_chart(_fig_precio, use_container_width=True)

    # MACD + RSI
    st.plotly_chart(_fig_macd, use_container_width=True)

    # ── Interpretación humana ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### ¿Qué nos dicen las señales?")
    fn = {"success": st.success, "error": st.error, "info": st.info}[_TIPOS[dec]]
    fn(_texto_interp)

    # ── Tabla comparativa multi-ticker ────────────────────────
    comp_rows = []
    for tk, r in resultados.items():
        comp_rows.append({
            "Ticker":    tk,
            "Señal":     _LABELS[r["decision"]],
            "Compras":   r["n_c"],
            "Ventas":    r["n_v"],
            "Neutrales": r["n_n"],
            "Puntaje":   r["puntaje"],
        })
    _df_comp = pd.DataFrame(comp_rows).sort_values("Puntaje", ascending=False)

    if len(resultados) > 1:
        st.markdown("---")
        st.markdown("#### Comparativa — Todos los Activos")
        st.dataframe(_df_comp, use_container_width=True, hide_index=True)

    # ── Descarga ──────────────────────────────────────────────
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    _metricas = [
        {"label": "Activo analizado",   "valor": activo_sel},
        {"label": "Decisión",           "valor": _LABELS[dec]},
        {"label": "Puntuación",         "valor": f"{res['puntaje']:+}/5"},
        {"label": "Señales de compra",  "valor": str(res["n_c"])},
        {"label": "Señales de venta",   "valor": str(res["n_v"])},
        {"label": "Señales neutrales",  "valor": str(res["n_n"])},
    ]
    # Convertir texto de interpretación a dict para el reporte
    _interps = [{
        "titulo":  f"{_LABELS[dec]} — {activo_sel}",
        "detalle": _texto_interp.replace("**", "").replace("  \n", " "),
        "tipo":    _TIPOS[dec],
    }]

    html_report = generar_html(
        modulo="Módulo 7 — Señales de Trading",
        ticker=", ".join(resultados.keys()),
        periodo=PERIODOS[periodo_sel],
        metricas=_metricas,
        secciones=[
            {"titulo": f"Semáforo de decisión — {activo_sel}",
             "fig": _fig_gauge},
            {"titulo": "¿Qué dice cada indicador?",
             "fig": _fig_bars},
            {"titulo": "Historial de señales sobre el precio",
             "caption": "Puntos verdes = señal de compra, puntos rojos = señal de venta.",
             "fig": _fig_precio},
            {"titulo": "MACD y RSI",
             "fig": _fig_macd},
        ],
        interpretaciones=_interps,
        tablas=[
            {"titulo": f"Señales actuales — {activo_sel}", "df": _df_señales},
            {"titulo": "Comparativa de todos los activos", "df": _df_comp},
        ],
        resumen=_texto_interp.replace("**", "").replace("  \n", "\n"),
    )
    excel_bytes = generar_excel(
        modulo="Módulo 7 — Señales de Trading",
        ticker=", ".join(resultados.keys()),
        metricas=_metricas,
        tablas=[
            {"titulo": f"Senales {activo_sel}", "df": _df_señales},
            {"titulo": "Comparativa",           "df": _df_comp},
        ],
        interpretaciones=_interps,
    )

    # ── Per-ticker: reporte individual ───────────────────────
    _per_ticker = {}
    for tk, res_tk in resultados.items():
        _dec_tk  = res_tk["decision"]
        _sñ_tk   = res_tk["señales"]
        _txt_tk  = interpretar(tk, _dec_tk, _sñ_tk,
                               res_tk["n_c"], res_tk["n_v"], res_tk["n_n"],
                               puntaje=res_tk["puntaje"])
        _fig_g_tk = fig_semaforo_gauge(_dec_tk, tk)
        _fig_b_tk = fig_indicadores_bar(_sñ_tk)
        _fig_p_tk = fig_precio_señales(res_tk["df"], res_tk["hist"], tk,
                                       int(sma_corta), int(sma_larga))
        _fig_m_tk = fig_macd_rsi(res_tk["df"])
        _df_sñ_tk = pd.DataFrame([
            {"Indicador": ind, "Señal": _LABELS[val], "Detalle": det}
            for ind, (val, det) in _sñ_tk.items()
        ])
        _met_tk = [
            {"label": "Decisión",         "valor": _LABELS[_dec_tk]},
            {"label": "Puntuación",       "valor": f"{res_tk['puntaje']:+}/5"},
            {"label": "Señales compra",   "valor": str(res_tk["n_c"])},
            {"label": "Señales venta",    "valor": str(res_tk["n_v"])},
            {"label": "Señales neutrales","valor": str(res_tk["n_n"])},
        ]
        _interps_tk = [{
            "titulo":  f"{_LABELS[_dec_tk]} — {tk}",
            "detalle": _txt_tk.replace("**", "").replace("  \n", " "),
            "tipo":    _TIPOS[_dec_tk],
        }]
        _html_tk = generar_html(
            modulo=f"Módulo 7 — Señales | {tk}",
            ticker=tk,
            periodo=PERIODOS[periodo_sel],
            metricas=_met_tk,
            secciones=[
                {"titulo": f"Semáforo — {tk}", "fig": _fig_g_tk},
                {"titulo": "Señales por indicador", "fig": _fig_b_tk},
                {"titulo": "Historial de señales en el precio", "fig": _fig_p_tk},
                {"titulo": "MACD y RSI", "fig": _fig_m_tk},
            ],
            interpretaciones=_interps_tk,
            tablas=[
                {"titulo": f"Señales actuales — {tk}", "df": _df_sñ_tk},
                {"titulo": "Comparativa todos los activos", "df": _df_comp},
            ],
            resumen=_txt_tk.replace("**", "").replace("  \n", "\n"),
        )
        _excel_tk = generar_excel(
            modulo=f"Módulo 7 — Señales | {tk}",
            ticker=tk,
            metricas=_met_tk,
            tablas=[
                {"titulo": f"Senales {tk}", "df": _df_sñ_tk},
                {"titulo": "Comparativa",   "df": _df_comp},
            ],
            interpretaciones=_interps_tk,
        )
        _per_ticker[tk] = {"html": _html_tk, "excel": _excel_tk}

    seccion_descarga(html_report, excel_bytes,
                     "_".join(resultados.keys()), "M7_Senales",
                     per_ticker=_per_ticker)
