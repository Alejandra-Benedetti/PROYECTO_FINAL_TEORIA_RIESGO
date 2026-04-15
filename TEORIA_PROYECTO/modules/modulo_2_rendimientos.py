# =============================================================
# modules/modulo_2_rendimientos.py
# RiskLab USTA — Módulo 2: Rendimientos y Estadística
# =============================================================
# Rendimientos simple / logarítmico
# Estadísticas descriptivas completas
# Pruebas de normalidad (Jarque-Bera, Shapiro-Wilk)
# Hechos estilizados: colas pesadas, clustering, apalancamiento
# Gráficos Plotly: serie, histograma, Q-Q, boxplot, volatilidad
# =============================================================

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from scipy import stats as sp_stats

# ─────────────────────────────────────────────────────────────
# 1. DESCARGA DE DATOS (Close)
# ─────────────────────────────────────────────────────────────

PERIODOS = {
    "6mo": "6 meses",
    "1y":  "1 año",
    "2y":  "2 años",
    "5y":  "5 años",
}


def descargar_close(ticker: str, periodo: str = "2y") -> pd.Series | None:
    """Descarga precios de cierre ajustados para un ticker."""
    try:
        df = yf.download(
            ticker, period=periodo,
            auto_adjust=True, progress=False,
        )
        if df is None or df.empty or len(df) < 30:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")
        return df["Close"].dropna().rename(ticker)
    except Exception as e:
        st.error(f"Error descargando {ticker}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# 2. CÁLCULO DE RENDIMIENTOS
# ─────────────────────────────────────────────────────────────

def calcular_rendimientos(precios: pd.Series,
                           metodo: str = "log") -> pd.Series:
    """
    Calcula rendimientos diarios.

    Fórmulas:
      Simple:      R_t = (P_t - P_{t-1}) / P_{t-1}
      Logarítmico: r_t = ln(P_t / P_{t-1})

    Args:
        precios: Serie de precios de cierre.
        metodo:  'log' (default) o 'simple'.
    """
    if metodo == "log":
        return np.log(precios / precios.shift(1)).dropna()
    return precios.pct_change().dropna()


# ─────────────────────────────────────────────────────────────
# 3. ESTADÍSTICAS DESCRIPTIVAS
# ─────────────────────────────────────────────────────────────

def estadisticas(r: pd.Series) -> dict:
    """
    Calcula estadísticas descriptivas completas.

    Fórmulas:
      μ  = (1/n) Σ r_t
      σ  = sqrt((1/n) Σ (r_t - μ)²)
      S  = (1/n Σ (r_t-μ)³) / σ³           (asimetría)
      K  = (1/n Σ (r_t-μ)⁴) / σ⁴  - 3     (curtosis exceso)

    Métricas anualizadas:
      μ_anual = μ * 252
      σ_anual = σ * sqrt(252)
      Sharpe  = μ_anual / σ_anual
    """
    n   = len(r)
    mu  = float(r.mean())
    sig = float(r.std(ddof=1))
    s   = float(r.skew())
    k   = float(r.kurtosis())          # curtosis exceso (Fisher)
    mn  = float(r.min())
    mx  = float(r.max())
    p5  = float(r.quantile(0.05))
    p95 = float(r.quantile(0.95))

    mu_a  = mu * 252
    sig_a = sig * np.sqrt(252)
    sharpe = mu_a / sig_a if sig_a > 0 else np.nan

    return {
        "n":           n,
        "media":       mu,
        "mediana":     float(r.median()),
        "std":         sig,
        "asimetria":   s,
        "curtosis":    k,
        "min":         mn,
        "max":         mx,
        "p5":          p5,
        "p95":         p95,
        "mu_anual":    mu_a,
        "sigma_anual": sig_a,
        "sharpe":      sharpe,
    }


# ─────────────────────────────────────────────────────────────
# 4. PRUEBAS DE NORMALIDAD
# ─────────────────────────────────────────────────────────────

def pruebas_normalidad(r: pd.Series) -> dict:
    """
    Aplica Jarque-Bera y Shapiro-Wilk a la serie de rendimientos.

    Jarque-Bera:
      JB = (n/6) * (S² + (K-3)²/4)
      H0: La distribución es normal.

    Shapiro-Wilk:
      Trabaja sobre muestra de hasta 5000 obs.
    """
    # Jarque-Bera
    jb_stat, jb_p = sp_stats.jarque_bera(r)

    # Shapiro-Wilk (muestra si n > 5000)
    muestra = r.sample(min(len(r), 5_000), random_state=42)
    sw_stat, sw_p = sp_stats.shapiro(muestra)

    return {
        "jb_stat":  float(jb_stat),
        "jb_p":     float(jb_p),
        "sw_stat":  float(sw_stat),
        "sw_p":     float(sw_p),
        "jb_normal":  jb_p > 0.05,
        "sw_normal":  sw_p > 0.05,
    }


# ─────────────────────────────────────────────────────────────
# 5. HECHOS ESTILIZADOS
# ─────────────────────────────────────────────────────────────

def hechos_estilizados(r: pd.Series, ventana: int = 21) -> dict:
    """
    Detecta los tres hechos estilizados clásicos:

    1. Colas pesadas   → curtosis > 3 (exceso > 0)
    2. Clustering      → autocorrelación de |r_t| > 0.1 en lag 1
    3. Apalancamiento  → correlación (r_t, σ_{t+k}) < 0
    """
    k_exc    = float(r.kurtosis())
    colas    = k_exc > 0

    # Clustering: autocorrelación de |rendimientos| lag-1
    abs_r  = r.abs()
    ac_lag1 = float(abs_r.autocorr(lag=1))
    clustering = ac_lag1 > 0.10

    # Efecto apalancamiento: corr(r_t, |r_{t+1}|)
    r_hoy    = r.iloc[:-1].values
    abs_man  = r.abs().iloc[1:].values
    lev_corr = float(np.corrcoef(r_hoy, abs_man)[0, 1])
    apalancamiento = lev_corr < -0.10

    # Volatilidad rodante para gráfico
    vol_roll = r.rolling(ventana).std() * np.sqrt(252)

    return {
        "curtosis_exceso": k_exc,
        "colas_pesadas":   colas,
        "ac_lag1":         ac_lag1,
        "clustering":      clustering,
        "lev_corr":        lev_corr,
        "apalancamiento":  apalancamiento,
        "vol_roll":        vol_roll,
    }


# ─────────────────────────────────────────────────────────────
# 6. GRÁFICOS PLOTLY
# ─────────────────────────────────────────────────────────────

_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,20,40,0.85)",
    font=dict(family="Inter, sans-serif", color="#e0e0e0"),
    margin=dict(l=10, r=10, t=40, b=10),
)


def fig_serie_rendimientos(r: pd.Series, ticker: str) -> go.Figure:
    """Línea de rendimientos diarios. Pregunta: ¿Es estable o muy volátil?"""
    sig = r.std()
    colores = ["#26a69a" if v >= 0 else "#ef5350" for v in r]

    fig = go.Figure()
    # Zona normal (±2σ)
    fig.add_hrect(
        y0=-2 * sig, y1=2 * sig,
        fillcolor="rgba(255,152,0,0.07)", line_width=0,
        annotation_text="Zona normal de cambios",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#FF9800"),
    )
    # Línea de rendimientos
    fig.add_trace(go.Scatter(
        x=r.index, y=r.values,
        mode="lines",
        name="Cambio diario",
        line=dict(color="#667eea", width=1.2),
        fill="tozeroy",
        fillcolor="rgba(102,126,234,0.08)",
    ))
    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.3)", width=1))

    pct_extremos = (r.abs() > 2 * sig).mean() * 100
    fig.update_layout(
        title=dict(
            text=f"{ticker} — ¿Es estable o muy volátil?  |  Días con cambios extremos: {pct_extremos:.1f}%",
            font=dict(size=15),
        ),
        xaxis_title="Fecha",
        yaxis_title="Cambio diario (%)",
        showlegend=False,
        height=340,
        **_DARK,
    )
    return fig


def fig_histograma(r: pd.Series, ticker: str) -> go.Figure:
    """Histograma simple de rendimientos. Pregunta: ¿Hay muchos cambios extremos?"""
    sig = r.std()
    # Colorear barras: rojo si caída extrema, verde si subida extrema, gris si normal
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=r.values,
        nbinsx=50,
        name="Días",
        marker_color="#667eea",
        opacity=0.80,
    ))
    # Línea de pérdida extrema (-2σ)
    fig.add_vline(
        x=-2 * sig,
        line=dict(color="#EF5350", width=2, dash="dash"),
        annotation_text="Pérdida fuerte",
        annotation_position="top",
        annotation_font=dict(color="#EF5350", size=11),
    )
    # Línea de ganancia extrema (+2σ)
    fig.add_vline(
        x=2 * sig,
        line=dict(color="#26a69a", width=2, dash="dash"),
        annotation_text="Ganancia fuerte",
        annotation_position="top",
        annotation_font=dict(color="#26a69a", size=11),
    )
    fig.add_vline(x=0, line=dict(color="rgba(255,255,255,0.3)", width=1))
    fig.update_layout(
        title=dict(
            text=f"{ticker} — ¿Hay muchos cambios extremos?",
            font=dict(size=15),
        ),
        xaxis_title="Cambio diario",
        yaxis_title="Cantidad de días",
        showlegend=False,
        height=340,
        **_DARK,
    )
    return fig


def fig_qqplot(r: pd.Series) -> go.Figure:
    """Q-Q plot: cuantiles empíricos vs normales teóricos."""
    r_sorted   = np.sort(r.values)
    n          = len(r_sorted)
    probs      = (np.arange(1, n + 1) - 0.5) / n
    teor       = sp_stats.norm.ppf(probs, r.mean(), r.std())

    # Línea de referencia perfecta (mínimos cuadrados)
    slope, intercept, *_ = sp_stats.linregress(teor, r_sorted)
    linea_y = slope * teor + intercept

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=teor, y=r_sorted,
        mode="markers",
        name="Datos",
        marker=dict(color="#667eea", size=3, opacity=0.7),
    ))
    fig.add_trace(go.Scatter(
        x=teor, y=linea_y,
        mode="lines",
        name="Normal perfecta",
        line=dict(color="#FF9800", width=2),
    ))
    fig.update_layout(
        title="Q-Q Plot — Normal",
        xaxis_title="Cuantiles teóricos",
        yaxis_title="Cuantiles empíricos",
        height=340, **_DARK,
    )
    return fig


def fig_boxplot(r: pd.Series, ticker: str) -> go.Figure:
    """Boxplot con puntos de outliers marcados."""
    q1, q3 = r.quantile(0.25), r.quantile(0.75)
    iqr     = q3 - q1
    out     = r[(r < q1 - 1.5*iqr) | (r > q3 + 1.5*iqr)]

    fig = go.Figure()
    fig.add_trace(go.Box(
        y=r.values,
        name=ticker,
        boxpoints=False,
        marker_color="#667eea",
        line_color="#667eea",
        fillcolor="rgba(102,126,234,0.3)",
        whiskerwidth=0.6,
    ))
    fig.add_trace(go.Scatter(
        x=[ticker] * len(out), y=out.values,
        mode="markers", name="Outliers",
        marker=dict(color="#ef5350", size=5, symbol="circle-open"),
    ))
    fig.update_layout(
        title="Boxplot — Dispersión y Outliers",
        yaxis_title="Rendimiento",
        height=340, showlegend=True, **_DARK,
    )
    return fig


def fig_volatilidad_clustering(r: pd.Series,
                                 vol_roll: pd.Series,
                                 ticker: str) -> go.Figure:
    """Serie de volatilidad rodante — evidencia de clustering."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=["Rendimientos |r_t|", f"Volatilidad Rodante (21d) — {ticker}"],
    )
    fig.add_trace(go.Scatter(
        x=r.index, y=r.abs().values,
        name="|Rendimiento|",
        line=dict(color="#9C27B0", width=1),
        fill="tozeroy", fillcolor="rgba(156,39,176,0.15)",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=vol_roll.index, y=vol_roll.values,
        name="Vol. Anualizada",
        line=dict(color="#FF9800", width=1.5),
        fill="tozeroy", fillcolor="rgba(255,152,0,0.12)",
    ), row=2, col=1)

    fig.update_layout(
        height=400, showlegend=False,
        title="Hechos Estilizados — Agrupamiento de Volatilidad",
        **_DARK,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 7. INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

def interpretar(stats_d: dict, norm_d: dict, hechos_d: dict) -> list[dict]:
    """
    Genera interpretaciones en lenguaje humano sobre rendimientos.

    Returns:
        Lista de dicts con claves: titulo, detalle, tipo
    """
    msgs = []
    sig_a = stats_d["sigma_anual"]
    s     = stats_d["asimetria"]

    # Nivel de cambios (volatilidad)
    if sig_a > 0.40:
        msgs.append({
            "titulo": "🔴 El activo tiene cambios muy fuertes y frecuentes",
            "detalle": (f"En promedio, el precio puede moverse un {sig_a:.0%} en un año. "
                        "Es un activo de muy alto riesgo."),
            "tipo": "error",
        })
    elif sig_a > 0.20:
        msgs.append({
            "titulo": "🟠 El activo tiene cambios considerables",
            "detalle": (f"Sus movimientos anuales son de aproximadamente {sig_a:.0%}. "
                        "Más agitado que el mercado promedio."),
            "tipo": "warning",
        })
    else:
        msgs.append({
            "titulo": "🟢 El activo tiene cambios moderados",
            "detalle": (f"Sus movimientos anuales son de aproximadamente {sig_a:.0%}. "
                        "Dentro de lo normal para el mercado."),
            "tipo": "success",
        })

    # Cambios extremos inesperados
    if hechos_d["colas_pesadas"]:
        msgs.append({
            "titulo": "🔴 Los cambios extremos ocurren más de lo esperado",
            "detalle": ("Este activo ha tenido caídas o subidas muy bruscas con más frecuencia "
                        "de lo que sería normal. Los eventos de sorpresa son más probables."),
            "tipo": "error",
        })
    else:
        msgs.append({
            "titulo": "🟢 Los cambios extremos son poco frecuentes",
            "detalle": "El comportamiento del activo es bastante predecible. Sin sorpresas excesivas.",
            "tipo": "success",
        })

    # Dirección de los cambios (asimetría)
    if s < -0.3:
        msgs.append({
            "titulo": "🔴 Las caídas tienden a ser más bruscas que las subidas",
            "detalle": ("Cuando baja, baja fuerte. Cuando sube, sube con más calma. "
                        "Eso aumenta el riesgo de pérdida rápida."),
            "tipo": "error",
        })
    elif s > 0.3:
        msgs.append({
            "titulo": "🟢 Las subidas tienden a ser más fuertes que las caídas",
            "detalle": ("Cuando sube, sube fuerte. Las caídas son más suaves. "
                        "Un perfil favorable para el inversor."),
            "tipo": "success",
        })
    else:
        msgs.append({
            "titulo": "🟡 Las subidas y caídas son bastante equilibradas",
            "detalle": "El activo no tiene una tendencia marcada ni a subir ni a caer de golpe.",
            "tipo": "info",
        })

    # Rachas de riesgo
    if hechos_d["clustering"]:
        msgs.append({
            "titulo": "🟠 Cuando hay movimientos fuertes, suelen venir varios seguidos",
            "detalle": ("Si el activo empieza a moverse mucho, ese periodo de agitación "
                        "tiende a continuar por varios días."),
            "tipo": "warning",
        })

    # Caídas generan más agitación
    if hechos_d["apalancamiento"]:
        msgs.append({
            "titulo": "🟠 Las caídas generan más nerviosismo que las subidas",
            "detalle": ("Después de una caída, el activo tiende a volverse más inestable. "
                        "Esto es normal en la mayoría de activos del mercado."),
            "tipo": "warning",
        })

    return msgs


# ─────────────────────────────────────────────────────────────
# 8. FUNCIÓN STREAMLIT — se llama desde dashboard.py
# ─────────────────────────────────────────────────────────────

def contenido_rendimientos():
    """Módulo 2 completo renderizado dentro del modal de RiskLab."""

    # ── Selector ──────────────────────────────────────────────
    col_t, col_p, col_m = st.columns([2, 1, 1])
    with col_t:
        ticker_input = st.text_input(
            "Ticker:",
            value=st.session_state.get("m2_ticker", "AAPL"),
            placeholder="Ej: AAPL, TSLA, BTC-USD",
            key="m2_ticker_input",
        ).strip().upper()
    with col_p:
        periodo_sel = st.selectbox(
            "Periodo:",
            options=list(PERIODOS.keys()),
            index=list(PERIODOS.keys()).index(
                st.session_state.get("m2_periodo", "2y")
            ),
            format_func=lambda k: PERIODOS[k],
            key="m2_periodo_sel",
        )
    with col_m:
        metodo_sel = st.selectbox(
            "Tipo rendimiento:",
            options=["log", "simple"],
            format_func=lambda x: "Logarítmico (recomendado)" if x == "log" else "Simple",
            key="m2_metodo_sel",
        )

    btn = st.button("Calcular", type="primary",
                    use_container_width=True, key="m2_btn")

    cache_key = f"m2_{ticker_input}_{periodo_sel}_{metodo_sel}"

    if btn or cache_key not in st.session_state:
        if not ticker_input:
            st.warning("Ingresa un ticker válido.")
            return
        with st.spinner(f"Descargando datos de {ticker_input}..."):
            precios = descargar_close(ticker_input, periodo_sel)
        if precios is None:
            st.error(f"No se encontraron datos para **{ticker_input}**.")
            return

        r = calcular_rendimientos(precios, metodo=metodo_sel)
        s = estadisticas(r)
        n = pruebas_normalidad(r)
        h = hechos_estilizados(r)

        st.session_state[cache_key] = {
            "precios": precios, "r": r,
            "stats": s, "norm": n, "hechos": h,
        }
        st.session_state["m2_ticker"]  = ticker_input
        st.session_state["m2_periodo"] = periodo_sel

    datos = st.session_state.get(cache_key)
    if datos is None:
        st.info("Presiona **Calcular** para iniciar el análisis.")
        return

    r   = datos["r"]
    s   = datos["stats"]
    n_d = datos["norm"]
    h_d = datos["hechos"]

    # ── Métricas simples ──────────────────────────────────────
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cambio promedio diario", f"{s['media']:+.2%}")
    c2.metric("Riesgo anual estimado",  f"{s['sigma_anual']:.1%}")
    c3.metric("Mejor día",              f"{s['max']:+.2%}")
    c4.metric("Peor día",               f"{s['min']:+.2%}")

    st.markdown("---")

    # ── Generar figuras ───────────────────────────────────────
    _fig_serie = fig_serie_rendimientos(r, ticker_input)
    _fig_hist  = fig_histograma(r, ticker_input)
    _fig_box   = fig_boxplot(r, ticker_input)
    interps    = interpretar(s, n_d, h_d)

    # ── Gráfico 1: Línea de retornos ──────────────────────────
    st.markdown("##### ¿Es estable o muy volátil?")
    st.caption("Si la línea está siempre cerca del centro, el activo es estable. Si sube y baja mucho, es volátil.")
    st.plotly_chart(_fig_serie, use_container_width=True)

    # ── Gráfico 2: Histograma simple ──────────────────────────
    st.markdown("##### ¿Hay muchos cambios extremos?")
    st.caption("Si hay muchas barras lejos del centro, el activo tiene cambios bruscos frecuentes.")
    col_h, col_b = st.columns(2)
    with col_h:
        st.plotly_chart(_fig_hist, use_container_width=True)

    # ── Gráfico 3: Boxplot ────────────────────────────────────
    with col_b:
        st.markdown("##### ¿Hay valores raros?")
        st.caption("Los puntos fuera de la caja son días con cambios inusuales.")
        st.plotly_chart(_fig_box, use_container_width=True)

    # ── Volatilidad en el tiempo (expander) ───────────────────
    with st.expander("Ver: ¿En qué momentos fue más agitado?", expanded=False):
        st.caption("La línea muestra cuándo el activo tuvo más cambios fuertes.")
        st.plotly_chart(
            fig_volatilidad_clustering(r, h_d["vol_roll"], ticker_input),
            use_container_width=True,
        )

    # ── Q-Q Plot (expander técnico) ───────────────────────────
    with st.expander("Ver análisis técnico avanzado", expanded=False):
        st.plotly_chart(fig_qqplot(r), use_container_width=True)
        jb_ok = n_d["jb_normal"]
        if jb_ok:
            st.success(f"Los cambios del activo son bastante predecibles (p={n_d['jb_p']:.4f}).")
        else:
            st.error(f"Los cambios extremos ocurren más de lo normal (p={n_d['jb_p']:.4f}). El riesgo real puede ser mayor al calculado.")

    # ── Interpretación humana ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### ¿Qué nos dicen los datos?")
    col_a, col_b = st.columns(2)
    for i, m in enumerate(interps):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")

    # ── Descarga ──────────────────────────────────────────────
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    _metricas = [
        {"label": "Cambio promedio diario", "valor": f"{s['media']:+.3%}"},
        {"label": "Riesgo anual estimado",  "valor": f"{s['sigma_anual']:.1%}"},
        {"label": "Retorno anual estimado", "valor": f"{s['mu_anual']:+.1%}"},
        {"label": "Sharpe ratio",           "valor": f"{s['sharpe']:.2f}"},
        {"label": "Mejor día",              "valor": f"{s['max']:+.2%}",
         "delta_tipo": "pos"},
        {"label": "Peor día",               "valor": f"{s['min']:+.2%}",
         "delta_tipo": "neg"},
        {"label": "VaR 5%",                 "valor": f"{s['p5']:.2%}"},
        {"label": "Observaciones",          "valor": str(s["n"])},
    ]
    _df_stats = pd.DataFrame([{
        "Estadístico":  k,
        "Valor":        f"{v:.6f}" if isinstance(v, float) else str(v)
    } for k, v in s.items()])
    _df_norm = pd.DataFrame([{
        "Prueba":       "Jarque-Bera",
        "p-value":      f"{n_d['jb_p']:.6f}",
        "Normal":       str(n_d["jb_normal"]),
    }, {
        "Prueba":       "Shapiro-Wilk",
        "p-value":      f"{n_d['sw_p']:.6f}",
        "Normal":       str(n_d["sw_normal"]),
    }])

    html_report = generar_html(
        modulo="Módulo 2 — Rendimientos y Estadística",
        ticker=ticker_input,
        periodo=PERIODOS[periodo_sel],
        metricas=_metricas,
        secciones=[
            {"titulo": "¿Es estable o muy volátil?",
             "caption": "Si la línea está cerca del centro, el activo es estable.",
             "fig": _fig_serie},
            {"titulo": "¿Hay muchos cambios extremos?",
             "caption": "Las barras lejos del centro son días con cambios bruscos.",
             "fig": _fig_hist},
            {"titulo": "Dispersión y Outliers",
             "caption": "Los puntos fuera de la caja son días con movimientos inusuales.",
             "fig": _fig_box},
        ],
        interpretaciones=interps,
        tablas=[
            {"titulo": "Estadísticas descriptivas", "df": _df_stats},
            {"titulo": "Pruebas de normalidad",     "df": _df_norm},
        ],
    )
    excel_bytes = generar_excel(
        modulo="Módulo 2 — Rendimientos y Estadística",
        ticker=ticker_input,
        metricas=_metricas,
        tablas=[
            {"titulo": "Estadísticas", "df": _df_stats},
            {"titulo": "Normalidad",   "df": _df_norm},
        ],
        interpretaciones=interps,
    )
    seccion_descarga(html_report, excel_bytes, ticker_input, "M2_Rendimientos")
