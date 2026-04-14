# =============================================================
# modules/modulo_3_garch.py
# RiskLab USTA — Módulo 3: ARCH / GARCH
# =============================================================
# Modelos: ARCH(1), GARCH(1,1), EGARCH(1,1)
# Comparación: Log-Likelihood, AIC, BIC
# Diagnóstico: residuos estandarizados, Jarque-Bera
# Pronóstico: N-pasos adelante + rolling forecast
# =============================================================

import warnings
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as sp_stats
from arch import arch_model

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────

PERIODOS = {"6mo": "6 meses", "1y": "1 año", "2y": "2 años", "5y": "5 años"}

_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,20,40,0.85)",
    font=dict(family="Inter, sans-serif", color="#e0e0e0"),
    margin=dict(l=10, r=10, t=45, b=10),
)

# ─────────────────────────────────────────────────────────────
# 1. DATOS
# ─────────────────────────────────────────────────────────────

def descargar_rendimientos(ticker: str, periodo: str = "2y") -> pd.Series | None:
    """
    Descarga rendimientos log * 100 (escalado para arch library).

    Returns:
        pd.Series con r_t = ln(P_t/P_{t-1}) * 100, o None si falla.
    """
    try:
        df = yf.download(
            ticker, period=periodo,
            auto_adjust=True, progress=False,
        )
        if df is None or df.empty or len(df) < 60:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")
        close = df["Close"].squeeze()
        r = np.log(close / close.shift(1)).dropna() * 100
        r.name = ticker
        return r
    except Exception as e:
        st.error(f"Error descargando {ticker}: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# 2. AJUSTE DE MODELOS
# ─────────────────────────────────────────────────────────────

def ajustar_modelos(r: pd.Series) -> dict:
    """
    Ajusta ARCH(1), GARCH(1,1) y EGARCH(1,1) sobre la serie.

    Fórmulas:
      ARCH(1):    σ²_t = α₀ + α₁ε²_{t-1}
      GARCH(1,1): σ²_t = α₀ + α₁ε²_{t-1} + β₁σ²_{t-1}
      EGARCH:     ln(σ²_t) = ω + α(ε_{t-1}/σ_{t-1})
                            + γ|ε_{t-1}/σ_{t-1}| + β·ln(σ²_{t-1})

    Returns:
        dict con resultados de cada modelo (o None si falla).
    """
    modelos = {
        "ARCH(1)":    arch_model(r, vol="ARCH",  p=1,      dist="normal"),
        "GARCH(1,1)": arch_model(r, vol="GARCH", p=1, q=1, dist="normal"),
        "EGARCH(1,1)":arch_model(r, vol="EGARCH",p=1, q=1, dist="normal"),
    }
    resultados = {}
    for nombre, modelo in modelos.items():
        try:
            res = modelo.fit(disp="off", show_warning=False)
            resultados[nombre] = res
        except Exception as e:
            st.warning(f"{nombre} no convergió: {e}")
            resultados[nombre] = None
    return resultados


def tabla_comparacion(resultados: dict) -> pd.DataFrame:
    """
    Genera tabla comparativa de métricas de ajuste.

    Criterios:
      ↑ Log-Likelihood → mejor ajuste
      ↓ AIC = -2·LL + 2k → penaliza parámetros
      ↓ BIC = -2·LL + k·ln(n) → penaliza más que AIC
    """
    filas = []
    for nombre, res in resultados.items():
        if res is None:
            filas.append({"Modelo": nombre, "Log-Likelihood": "—",
                          "AIC": "—", "BIC": "—", "Params": "—"})
            continue
        filas.append({
            "Modelo":         nombre,
            "Log-Likelihood": f"{res.loglikelihood:,.2f}",
            "AIC":            f"{res.aic:,.2f}",
            "BIC":            f"{res.bic:,.2f}",
            "Params":         len(res.params),
        })
    return pd.DataFrame(filas)


def mejor_modelo(resultados: dict) -> str:
    """Devuelve el nombre del modelo con menor AIC."""
    validos = {n: r for n, r in resultados.items() if r is not None}
    if not validos:
        return "—"
    return min(validos, key=lambda n: validos[n].aic)


# ─────────────────────────────────────────────────────────────
# 3. DIAGNÓSTICO
# ─────────────────────────────────────────────────────────────

def diagnosticar(res) -> dict:
    """
    Calcula residuos estandarizados y prueba Jarque-Bera.

    Residuos estandarizados: z_t = ε_t / σ_t
    Idealmente z_t ~ N(0,1) si el modelo es correcto.
    """
    z   = res.resid / res.conditional_volatility
    jb_stat, jb_p = sp_stats.jarque_bera(z.dropna())
    return {
        "z":      z,
        "jb_stat":float(jb_stat),
        "jb_p":   float(jb_p),
        "normal": jb_p > 0.05,
    }


# ─────────────────────────────────────────────────────────────
# 4. PRONÓSTICO
# ─────────────────────────────────────────────────────────────

def pronosticar(res, horizon: int = 10) -> pd.DataFrame:
    """
    Genera pronóstico de varianza N-pasos adelante.
    EGARCH con horizon > 1 requiere method='simulation' (no admite analítico).

    Returns:
        DataFrame con columnas: Paso, Varianza, Vol. (%), Vol. Anual
    """
    try:
        fc = res.forecast(horizon=horizon, reindex=False)
    except ValueError:
        # EGARCH no soporta pronóstico analítico para horizon > 1
        fc = res.forecast(horizon=horizon, reindex=False, method="simulation")
    var_f = fc.variance.iloc[-1].values
    return pd.DataFrame({
        "Paso":       range(1, horizon + 1),
        "Varianza":   var_f,
        "Vol. (%)":   np.sqrt(var_f),
        "Vol. Anual": np.sqrt(var_f) * np.sqrt(252),
    })


# ─────────────────────────────────────────────────────────────
# 5. GRÁFICOS
# ─────────────────────────────────────────────────────────────

def fig_volatilidad_condicional(res, r: pd.Series, nombre: str) -> go.Figure:
    """Rendimientos + volatilidad condicional superpuesta."""
    vol = res.conditional_volatility

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.5, 0.5],
        subplot_titles=["Rendimientos (%)", f"Volatilidad Condicional — {nombre}"],
    )
    # Rendimientos
    colores = ["#26a69a" if v >= 0 else "#ef5350" for v in r]
    fig.add_trace(go.Bar(
        x=r.index, y=r.values,
        name="r_t (%)", marker_color=colores, opacity=0.7,
    ), row=1, col=1)

    # Volatilidad condicional
    fig.add_trace(go.Scatter(
        x=vol.index, y=vol.values,
        name="σ_t (%)", line=dict(color="#FF9800", width=1.8),
        fill="tozeroy", fillcolor="rgba(255,152,0,0.10)",
    ), row=2, col=1)

    fig.update_layout(
        height=480, showlegend=False,
        title=f"Volatilidad Condicional — {nombre}",
        **_DARK,
    )
    return fig


def fig_residuos(diag: dict, nombre: str) -> go.Figure:
    """Residuos estandarizados + distribución."""
    z = diag["z"].dropna()

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Serie de Residuos z_t", "Distribución de z_t"],
    )
    colores = ["#26a69a" if v >= 0 else "#ef5350" for v in z]
    fig.add_trace(go.Bar(
        x=z.index, y=z.values,
        name="z_t", marker_color=colores, opacity=0.7,
    ), row=1, col=1)

    # Histograma + normal
    x_n   = np.linspace(z.min(), z.max(), 200)
    y_n   = sp_stats.norm.pdf(x_n, 0, 1)
    fig.add_trace(go.Histogram(
        x=z.values, nbinsx=50,
        histnorm="probability density",
        marker_color="#667eea", opacity=0.65, name="Hist.",
    ), row=1, col=2)
    fig.add_trace(go.Scatter(
        x=x_n, y=y_n, name="N(0,1)",
        line=dict(color="#FF9800", width=2),
    ), row=1, col=2)

    color_t = "rgba(38,166,154,0.2)" if diag["normal"] else "rgba(239,83,80,0.2)"
    fig.add_annotation(
        text=f"JB p-value: {diag['jb_p']:.4f} — {'Normal ✓' if diag['normal'] else 'No normal ✗'}",
        xref="paper", yref="paper", x=0.5, y=1.08,
        showarrow=False, font=dict(size=12),
        bgcolor=color_t, bordercolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        height=380, showlegend=False,
        title=f"Diagnóstico de Residuos — {nombre}",
        **_DARK,
    )
    return fig


def fig_pronostico(res, r: pd.Series, horizon: int, nombre: str) -> go.Figure:
    """Volatilidad histórica + pronóstico N-pasos."""
    vol_hist = res.conditional_volatility
    fc_df    = pronosticar(res, horizon)

    # Fechas futuras aprox. (días hábiles)
    ultimo = vol_hist.index[-1]
    fechas_fc = pd.bdate_range(start=ultimo, periods=horizon + 1)[1:]

    fig = go.Figure()
    # Histórico (últimos 120 días)
    fig.add_trace(go.Scatter(
        x=vol_hist.index[-120:],
        y=vol_hist.values[-120:],
        name="Vol. histórica", line=dict(color="#667eea", width=1.5),
    ))
    # Pronóstico
    fig.add_trace(go.Scatter(
        x=fechas_fc, y=fc_df["Vol. (%)"].values,
        name="Pronóstico",
        line=dict(color="#FF9800", width=2, dash="dash"),
        mode="lines+markers",
        marker=dict(size=6),
    ))
    # Banda de incertidumbre ±1σ del pronóstico
    sigma_fc = fc_df["Vol. (%)"].values
    fig.add_trace(go.Scatter(
        x=list(fechas_fc) + list(fechas_fc[::-1]),
        y=list(sigma_fc * 1.2) + list(sigma_fc * 0.8),
        fill="toself", fillcolor="rgba(255,152,0,0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Banda ±20%",
    ))
    fig.update_layout(
        title=f"Pronóstico de Volatilidad ({horizon} días) — {nombre}",
        xaxis_title="Fecha", yaxis_title="Volatilidad (%)",
        height=380, legend=dict(orientation="h", y=1.02),
        **_DARK,
    )
    return fig


def fig_comparacion_aic(resultados: dict) -> go.Figure:
    """Gráfico de barras comparando AIC y BIC de los modelos."""
    nombres, aics, bics = [], [], []
    for n, r in resultados.items():
        if r is not None:
            nombres.append(n)
            aics.append(r.aic)
            bics.append(r.bic)

    fig = go.Figure()
    fig.add_trace(go.Bar(name="AIC", x=nombres, y=aics,
                         marker_color="#667eea", opacity=0.85))
    fig.add_trace(go.Bar(name="BIC", x=nombres, y=bics,
                         marker_color="#FF9800", opacity=0.85))
    fig.update_layout(
        title="Comparación AIC / BIC (menor = mejor)",
        yaxis_title="Criterio",
        barmode="group", height=320,
        legend=dict(orientation="h", y=1.02),
        **_DARK,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 6. INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

def interpretar(resultados: dict, mejor: str,
                diag: dict, fc_df: pd.DataFrame,
                r: pd.Series) -> list[dict]:
    """Genera señales interpretativas automáticas."""
    msgs = []
    res_mejor = resultados.get(mejor)

    # Mejor modelo
    msgs.append({
        "titulo": f"🏆 Mejor modelo: {mejor}",
        "detalle": (f"Menor AIC = {res_mejor.aic:,.2f}. "
                    f"Mayor log-verosimilitud = {res_mejor.loglikelihood:,.2f}."),
        "tipo": "success",
    })

    # Persistencia
    if mejor == "GARCH(1,1)" and res_mejor is not None:
        params = res_mejor.params
        a = float(params.get("alpha[1]", 0))
        b = float(params.get("beta[1]", 0))
        pers = a + b
        tipo_p = "error" if pers > 0.97 else ("warning" if pers > 0.90 else "info")
        msgs.append({
            "titulo": f"📊 Persistencia GARCH: α+β = {pers:.4f}",
            "detalle": ("Alta persistencia: la volatilidad tarda mucho en volver a su media."
                        if pers > 0.90 else
                        "Persistencia moderada: la volatilidad revierte con rapidez razonable."),
            "tipo": tipo_p,
        })

    # Residuos
    if not diag["normal"]:
        msgs.append({
            "titulo": "🔴 Residuos no normales",
            "detalle": (f"JB p-value = {diag['jb_p']:.4f} < 0.05. "
                        "El modelo no captura completamente las colas pesadas. "
                        "Considerar distribución t-Student."),
            "tipo": "error",
        })
    else:
        msgs.append({
            "titulo": "🟢 Residuos compatibles con normalidad",
            "detalle": f"JB p-value = {diag['jb_p']:.4f} ≥ 0.05. Buen ajuste.",
            "tipo": "success",
        })

    # Volatilidad actual vs pronóstico
    vol_actual = float(res_mejor.conditional_volatility.iloc[-1]) if res_mejor else 0
    vol_pron   = float(fc_df["Vol. (%)"].mean())
    if vol_pron > vol_actual * 1.05:
        msgs.append({
            "titulo": "⚠️ Aumento de volatilidad proyectado",
            "detalle": f"Volatilidad actual: {vol_actual:.4f}% → Pronóstico medio: {vol_pron:.4f}%. Se espera mayor riesgo.",
            "tipo": "warning",
        })
    elif vol_pron < vol_actual * 0.95:
        msgs.append({
            "titulo": "📉 Disminución de volatilidad proyectada",
            "detalle": f"Volatilidad actual: {vol_actual:.4f}% → Pronóstico medio: {vol_pron:.4f}%. Entorno más estable.",
            "tipo": "success",
        })
    else:
        msgs.append({
            "titulo": "↔️ Volatilidad estable proyectada",
            "detalle": f"Pronóstico similar al nivel actual ({vol_pron:.4f}%).",
            "tipo": "info",
        })

    # EGARCH vs GARCH — asimetría
    r_egarch = resultados.get("EGARCH(1,1)")
    if r_egarch is not None:
        try:
            gamma = float(r_egarch.params.get("gamma[1]", 0))
            if gamma < -0.05:
                msgs.append({
                    "titulo": "🟠 Efecto apalancamiento confirmado (EGARCH)",
                    "detalle": f"γ = {gamma:.4f} < 0. Las caídas generan más volatilidad que las subidas de igual magnitud.",
                    "tipo": "warning",
                })
        except Exception:
            pass

    return msgs


# ─────────────────────────────────────────────────────────────
# 7. FUNCIÓN STREAMLIT
# ─────────────────────────────────────────────────────────────

def contenido_garch():
    """Módulo 3 completo renderizado dentro del modal de RiskLab."""

    # ── Controles ─────────────────────────────────────────────
    col_t, col_p, col_h = st.columns([2, 1, 1])
    with col_t:
        ticker_input = st.text_input(
            "Ticker:", value=st.session_state.get("m3_ticker", "AAPL"),
            placeholder="Ej: AAPL, TSLA, BTC-USD",
            key="m3_ticker_input",
        ).strip().upper()
    with col_p:
        periodo_sel = st.selectbox(
            "Periodo:",
            options=list(PERIODOS.keys()),
            index=list(PERIODOS.keys()).index(st.session_state.get("m3_periodo", "2y")),
            format_func=lambda k: PERIODOS[k],
            key="m3_periodo_sel",
        )
    with col_h:
        horizon = st.number_input(
            "Días pronóstico:", min_value=5, max_value=60,
            value=10, step=5, key="m3_horizon",
        )

    btn = st.button("Estimar Modelos", type="primary",
                    use_container_width=True, key="m3_btn")

    cache_key = f"m3_{ticker_input}_{periodo_sel}"

    if btn or cache_key not in st.session_state:
        if not ticker_input:
            st.warning("Ingresa un ticker válido.")
            return
        with st.spinner(f"Descargando {ticker_input} y ajustando ARCH/GARCH/EGARCH..."):
            r = descargar_rendimientos(ticker_input, periodo_sel)
            if r is None:
                st.error(f"Sin datos para **{ticker_input}**.")
                return
            resultados = ajustar_modelos(r)

        validos = {n: v for n, v in resultados.items() if v is not None}
        if not validos:
            st.error("Ningún modelo convergió. Prueba con otro ticker o periodo.")
            return

        st.session_state[cache_key] = {"r": r, "resultados": resultados}
        st.session_state["m3_ticker"]  = ticker_input
        st.session_state["m3_periodo"] = periodo_sel

    datos = st.session_state.get(cache_key)
    if datos is None:
        st.info("Presiona **Estimar Modelos** para iniciar.")
        return

    r         = datos["r"]
    resultados= datos["resultados"]
    mejor_n   = mejor_modelo(resultados)
    res_mejor = resultados[mejor_n]

    # ── Fórmulas ──────────────────────────────────────────────
    with st.expander("Fórmulas de los modelos", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**ARCH(1)**")
            st.latex(r"\sigma_t^2 = \alpha_0 + \alpha_1\epsilon_{t-1}^2")
        with c2:
            st.markdown("**GARCH(1,1)**")
            st.latex(r"\sigma_t^2 = \alpha_0 + \alpha_1\epsilon_{t-1}^2 + \beta_1\sigma_{t-1}^2")
        with c3:
            st.markdown("**EGARCH(1,1)**")
            st.latex(r"\ln(\sigma_t^2) = \omega + \alpha\frac{\epsilon_{t-1}}{\sigma_{t-1}} + \gamma\left|\frac{\epsilon_{t-1}}{\sigma_{t-1}}\right| + \beta\ln(\sigma_{t-1}^2)")

    # ── Tabla comparativa ─────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Comparación de Modelos")
    st.info(f"**Mejor modelo por AIC: {mejor_n}**  —  Mayor Log-Likelihood → mejor ajuste  |  Menor AIC/BIC → mejor modelo")

    tabla = tabla_comparacion(resultados)
    st.dataframe(tabla, use_container_width=True, hide_index=True)

    st.plotly_chart(fig_comparacion_aic(resultados), use_container_width=True)

    # ── Parámetros del mejor modelo ───────────────────────────
    st.markdown(f"#### Parámetros — {mejor_n}")
    params_df = pd.DataFrame({
        "Parámetro": res_mejor.params.index,
        "Valor":     res_mejor.params.values.round(6),
        "Std. Error":res_mejor.std_err.values.round(6),
        "t-stat":    res_mejor.tvalues.values.round(4),
        "p-value":   res_mejor.pvalues.values.round(6),
    })
    st.dataframe(params_df, use_container_width=True, hide_index=True)

    # ── Volatilidad condicional ────────────────────────────────
    st.markdown("---")
    st.markdown("#### Volatilidad Condicional")
    st.plotly_chart(
        fig_volatilidad_condicional(res_mejor, r, mejor_n),
        use_container_width=True,
    )

    # ── Diagnóstico ───────────────────────────────────────────
    st.markdown("#### Diagnóstico de Residuos")
    diag = diagnosticar(res_mejor)
    st.plotly_chart(fig_residuos(diag, mejor_n), use_container_width=True)

    col_jb1, col_jb2, col_jb3 = st.columns(3)
    col_jb1.metric("JB Estadístico", f"{diag['jb_stat']:,.2f}")
    col_jb2.metric("JB p-value",     f"{diag['jb_p']:.6f}")
    col_jb3.metric("Residuos normales",
                   "Sí ✓" if diag["normal"] else "No ✗",
                   delta_color="normal" if diag["normal"] else "inverse",
                   delta="p ≥ 0.05" if diag["normal"] else "p < 0.05")

    # ── Pronóstico ────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"#### Pronóstico de Volatilidad — {int(horizon)} días")
    fc_df = pronosticar(res_mejor, int(horizon))
    st.plotly_chart(fig_pronostico(res_mejor, r, int(horizon), mejor_n),
                    use_container_width=True)

    col_fc1, col_fc2, col_fc3 = st.columns(3)
    col_fc1.metric("Vol. actual (%)", f"{res_mejor.conditional_volatility.iloc[-1]:.4f}")
    col_fc2.metric("Vol. pron. media (%)", f"{fc_df['Vol. (%)'].mean():.4f}")
    col_fc3.metric("Vol. anual pron.", f"{fc_df['Vol. Anual'].mean() * np.sqrt(252) / 100:.2%}")

    with st.expander("Tabla de pronóstico completa"):
        fc_show = fc_df.copy()
        fc_show["Vol. (%)"]    = fc_show["Vol. (%)"].map("{:.4f}".format)
        fc_show["Vol. Anual"]  = fc_show["Vol. Anual"].map("{:.4f}".format)
        fc_show["Varianza"]    = fc_show["Varianza"].map("{:.6f}".format)
        st.dataframe(fc_show, use_container_width=True, hide_index=True)

    # ── Interpretación automática ─────────────────────────────
    st.markdown("---")
    st.markdown("#### Interpretación Automática")
    msgs = interpretar(resultados, mejor_n, diag, fc_df, r)
    col_a, col_b = st.columns(2)
    for i, m in enumerate(msgs):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")
