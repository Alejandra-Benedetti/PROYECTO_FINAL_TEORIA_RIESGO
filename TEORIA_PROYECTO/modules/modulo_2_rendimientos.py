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
    """Serie temporal de rendimientos con bandas ±1σ y ±2σ."""
    mu  = r.mean()
    sig = r.std()

    colores = ["#26a69a" if v >= 0 else "#ef5350" for v in r]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=r.index, y=r.values,
        name="Rendimiento diario",
        marker_color=colores, opacity=0.85,
    ))

    for k, color, label in [(1, "rgba(255,152,0,0.25)", "±1σ"),
                              (2, "rgba(239,83,80,0.15)", "±2σ")]:
        fig.add_hrect(y0=mu - k*sig, y1=mu + k*sig,
                      fillcolor=color, line_width=0, annotation_text=label,
                      annotation_position="left")

    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.3)", width=1))
    fig.update_layout(
        title=f"{ticker} — Serie de Rendimientos Logarítmicos",
        xaxis_title="Fecha", yaxis_title="Rendimiento",
        showlegend=False, height=340, **_DARK,
    )
    return fig


def fig_histograma(r: pd.Series, ticker: str) -> go.Figure:
    """Histograma de rendimientos vs curva normal teórica."""
    mu, sig = r.mean(), r.std()
    x_norm  = np.linspace(r.min(), r.max(), 300)
    y_norm  = sp_stats.norm.pdf(x_norm, mu, sig)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=r.values, nbinsx=60,
        name="Rendimientos",
        histnorm="probability density",
        marker_color="#667eea", opacity=0.75,
    ))
    fig.add_trace(go.Scatter(
        x=x_norm, y=y_norm,
        name="Normal teórica",
        line=dict(color="#FF9800", width=2.5),
    ))
    # Curva KDE empírica
    kde = sp_stats.gaussian_kde(r)
    fig.add_trace(go.Scatter(
        x=x_norm, y=kde(x_norm),
        name="KDE empírica",
        line=dict(color="#26a69a", width=2, dash="dot"),
    ))
    fig.update_layout(
        title="Histograma + Distribución Normal",
        xaxis_title="Rendimiento", yaxis_title="Densidad",
        legend=dict(orientation="h", y=1.02, x=0),
        height=340, **_DARK,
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
    Genera interpretaciones automáticas sobre rendimientos.

    Returns:
        Lista de dicts con claves: titulo, detalle, tipo
    """
    msgs = []
    sig_a = stats_d["sigma_anual"]
    s     = stats_d["asimetria"]
    k     = stats_d["curtosis"]

    # Volatilidad
    if sig_a > 0.40:
        msgs.append({"titulo": "🔴 Alta volatilidad extrema",
                     "detalle": f"Volatilidad anualizada de {sig_a:.1%}. Activo de muy alto riesgo.",
                     "tipo": "error"})
    elif sig_a > 0.20:
        msgs.append({"titulo": "🟠 Alta volatilidad",
                     "detalle": f"Volatilidad anualizada de {sig_a:.1%}. Por encima de la media del mercado.",
                     "tipo": "warning"})
    else:
        msgs.append({"titulo": "🟢 Volatilidad moderada",
                     "detalle": f"Volatilidad anualizada de {sig_a:.1%}. Dentro de rangos normales.",
                     "tipo": "success"})

    # Normalidad Jarque-Bera
    if not norm_d["jb_normal"]:
        msgs.append({"titulo": "🔴 Distribución no normal (Jarque-Bera)",
                     "detalle": f"p-value = {norm_d['jb_p']:.4f} < 0.05. Los rendimientos NO siguen una distribución normal.",
                     "tipo": "error"})
    else:
        msgs.append({"titulo": "🟢 Distribución compatible con normalidad (JB)",
                     "detalle": f"p-value = {norm_d['jb_p']:.4f} ≥ 0.05.",
                     "tipo": "success"})

    # Colas pesadas
    if hechos_d["colas_pesadas"]:
        msgs.append({"titulo": "🔴 Colas pesadas detectadas",
                     "detalle": f"Curtosis exceso = {k:.2f} > 0. Mayor riesgo de eventos extremos inesperados.",
                     "tipo": "error"})
    else:
        msgs.append({"titulo": "🟡 Curtosis normal",
                     "detalle": f"Curtosis exceso = {k:.2f}. Sin evidencia de colas pesadas.",
                     "tipo": "info"})

    # Asimetría
    if s < -0.3:
        msgs.append({"titulo": "🔴 Asimetría negativa",
                     "detalle": f"Skewness = {s:.3f}. Más caídas fuertes que subidas. Riesgo de pérdida elevado.",
                     "tipo": "error"})
    elif s > 0.3:
        msgs.append({"titulo": "🟢 Asimetría positiva",
                     "detalle": f"Skewness = {s:.3f}. Más subidas fuertes que caídas. Favorable.",
                     "tipo": "success"})
    else:
        msgs.append({"titulo": "🟡 Asimetría aproximadamente simétrica",
                     "detalle": f"Skewness = {s:.3f}. Distribución relativamente balanceada.",
                     "tipo": "info"})

    # Clustering de volatilidad
    if hechos_d["clustering"]:
        msgs.append({"titulo": "🟠 Agrupamiento de volatilidad (Clustering)",
                     "detalle": f"Autocorrelación de |r_t| = {hechos_d['ac_lag1']:.3f}. Periodos de alta volatilidad tienden a persistir.",
                     "tipo": "warning"})

    # Efecto apalancamiento
    if hechos_d["apalancamiento"]:
        msgs.append({"titulo": "🟠 Efecto apalancamiento",
                     "detalle": f"Corr(r_t, |r_{{t+1}}|) = {hechos_d['lev_corr']:.3f}. Las caídas generan mayor volatilidad futura que las subidas.",
                     "tipo": "warning"})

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

    r      = datos["r"]
    s      = datos["stats"]
    n_d    = datos["norm"]
    h_d    = datos["hechos"]

    # ── Fórmulas ──────────────────────────────────────────────
    with st.expander("Fórmulas utilizadas", expanded=False):
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            st.latex(r"r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right)")
            st.caption("Rendimiento logarítmico")
            st.latex(r"\mu = \frac{1}{n}\sum_{t=1}^{n} r_t")
            st.caption("Media")
        with col_f2:
            st.latex(r"\sigma = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(r_t - \mu)^2}")
            st.caption("Desviación estándar")
            st.latex(r"JB = \frac{n}{6}\!\left(S^2 + \frac{(K-3)^2}{4}\right)")
            st.caption("Jarque-Bera")

    # ── Métricas generales ────────────────────────────────────
    st.markdown("---")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Observaciones",  f"{s['n']:,}")
    c2.metric("Media diaria",   f"{s['media']:+.4%}")
    c3.metric("Vol. diaria",    f"{s['std']:.4%}")
    c4.metric("Vol. anual",     f"{s['sigma_anual']:.2%}")
    c5.metric("Sharpe anual",   f"{s['sharpe']:.3f}")
    c6.metric("Ret. anual",     f"{s['mu_anual']:+.2%}")

    c7, c8, c9, c10, c11, c12 = st.columns(6)
    c7.metric("Asimetría",    f"{s['asimetria']:+.4f}")
    c8.metric("Curtosis exc.", f"{s['curtosis']:+.4f}")
    c9.metric("Mín.",         f"{s['min']:+.4%}")
    c10.metric("Máx.",        f"{s['max']:+.4%}")
    c11.metric("VaR (5%)",    f"{s['p5']:+.4%}")
    c12.metric("CVaR (5%)",   f"{float(r[r <= s['p5']].mean()):+.4%}")

    # ── Gráfico: Serie de rendimientos ────────────────────────
    st.plotly_chart(fig_serie_rendimientos(r, ticker_input),
                    use_container_width=True)

    # ── Histograma + Q-Q plot ─────────────────────────────────
    col_h, col_q = st.columns(2)
    with col_h:
        st.plotly_chart(fig_histograma(r, ticker_input),
                        use_container_width=True)
    with col_q:
        st.plotly_chart(fig_qqplot(r), use_container_width=True)

    # ── Boxplot ───────────────────────────────────────────────
    col_b, col_v = st.columns(2)
    with col_b:
        st.plotly_chart(fig_boxplot(r, ticker_input),
                        use_container_width=True)
    with col_v:
        st.plotly_chart(fig_volatilidad_clustering(r, h_d["vol_roll"], ticker_input),
                        use_container_width=True)

    # ── Pruebas de normalidad ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### Pruebas de Normalidad")
    nt1, nt2 = st.columns(2)
    with nt1:
        jb_ok = n_d["jb_normal"]
        st.metric("Jarque-Bera p-value",
                  f"{n_d['jb_p']:.6f}",
                  delta="Normal" if jb_ok else "No normal",
                  delta_color="normal" if jb_ok else "inverse")
        st.caption(f"Estadístico JB = {n_d['jb_stat']:,.2f}")
    with nt2:
        sw_ok = n_d["sw_normal"]
        st.metric("Shapiro-Wilk p-value",
                  f"{n_d['sw_p']:.6f}",
                  delta="Normal" if sw_ok else "No normal",
                  delta_color="normal" if sw_ok else "inverse")
        st.caption(f"Estadístico W = {n_d['sw_stat']:.6f}")

    if not n_d["jb_normal"] and not n_d["sw_normal"]:
        st.error("Ambas pruebas rechazan la normalidad. Los modelos basados en distribución normal **subestimarán el riesgo** real.")
    elif not n_d["jb_normal"] or not n_d["sw_normal"]:
        st.warning("Una prueba rechaza la normalidad. Usar con precaución modelos paramétricos.")
    else:
        st.success("Ambas pruebas son compatibles con normalidad.")

    # ── Hechos estilizados ────────────────────────────────────
    st.markdown("#### Hechos Estilizados")
    he1, he2, he3 = st.columns(3)
    with he1:
        ico = "🔴" if h_d["colas_pesadas"] else "🟢"
        st.metric("Colas pesadas",
                  "Sí" if h_d["colas_pesadas"] else "No",
                  delta=f"Curtosis exceso = {h_d['curtosis_exceso']:.2f}")
        st.caption(f"{ico} Curtosis exceso > 0 → más eventos extremos que la normal.")
    with he2:
        ico = "🟠" if h_d["clustering"] else "🟢"
        st.metric("Clustering volatilidad",
                  "Detectado" if h_d["clustering"] else "No detectado",
                  delta=f"AC lag-1 = {h_d['ac_lag1']:.3f}")
        st.caption(f"{ico} Autocorrelación de |r_t| > 0.10 → volatilidad persistente.")
    with he3:
        ico = "🟠" if h_d["apalancamiento"] else "🟢"
        st.metric("Efecto apalancamiento",
                  "Detectado" if h_d["apalancamiento"] else "No detectado",
                  delta=f"Corr = {h_d['lev_corr']:.3f}")
        st.caption(f"{ico} Corr negativa → caídas generan más volatilidad futura.")

    # ── Interpretación automática ─────────────────────────────
    st.markdown("---")
    st.markdown("#### Interpretación Automática")
    interps = interpretar(s, n_d, h_d)
    col_a, col_b = st.columns(2)
    for i, m in enumerate(interps):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")
