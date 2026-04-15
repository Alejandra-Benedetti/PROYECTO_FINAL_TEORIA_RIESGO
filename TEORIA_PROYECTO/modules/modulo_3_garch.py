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
    """Volatilidad en el tiempo. Pregunta: ¿Cuándo hay más riesgo?"""
    vol = res.conditional_volatility
    vol_actual = float(vol.iloc[-1])
    vol_media  = float(vol.mean())
    nivel = "ALTO" if vol_actual > vol_media * 1.1 else ("BAJO" if vol_actual < vol_media * 0.9 else "NORMAL")

    fig = go.Figure()
    # Zona de referencia (media ± 50%)
    fig.add_hrect(
        y0=0, y1=vol_media,
        fillcolor="rgba(38,166,154,0.06)", line_width=0,
        annotation_text="Nivel de riesgo normal",
        annotation_position="top right",
        annotation_font=dict(color="#26a69a", size=11),
    )
    fig.add_trace(go.Scatter(
        x=vol.index, y=vol.values,
        name="Nivel de riesgo",
        line=dict(color="#FF9800", width=2.2),
        fill="tozeroy", fillcolor="rgba(255,152,0,0.10)",
    ))
    fig.add_hline(
        y=vol_media,
        line=dict(color="rgba(255,255,255,0.35)", dash="dash", width=1.5),
        annotation_text=f"Promedio: {vol_media:.2f}%",
        annotation_position="right",
        annotation_font=dict(size=11),
    )
    fig.update_layout(
        title=dict(
            text=f"¿Cuándo hay más riesgo?  |  Riesgo actual: {vol_actual:.2f}% ({nivel})",
            font=dict(size=15),
        ),
        xaxis_title="Fecha",
        yaxis_title="Nivel de riesgo diario (%)",
        height=380,
        showlegend=False,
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
    """Genera señales interpretativas en lenguaje humano."""
    msgs = []
    res_mejor = resultados.get(mejor)

    # Nivel de riesgo actual vs pronóstico
    vol_actual = float(res_mejor.conditional_volatility.iloc[-1]) if res_mejor else 0
    vol_pron   = float(fc_df["Vol. (%)"].mean())

    if vol_pron > vol_actual * 1.05:
        msgs.append({
            "titulo": "🔴 El riesgo podría aumentar próximamente",
            "detalle": (f"El nivel de riesgo actual es {vol_actual:.2f}%. "
                        f"El modelo estima que podría subir a {vol_pron:.2f}% en los próximos días."),
            "tipo": "error",
        })
    elif vol_pron < vol_actual * 0.95:
        msgs.append({
            "titulo": "🟢 El riesgo podría reducirse próximamente",
            "detalle": (f"El nivel de riesgo actual es {vol_actual:.2f}%. "
                        f"El modelo estima que podría bajar a {vol_pron:.2f}%. "
                        "Un entorno más tranquilo se avecina."),
            "tipo": "success",
        })
    else:
        msgs.append({
            "titulo": "🟡 El riesgo se mantiene estable",
            "detalle": (f"El nivel de riesgo actual ({vol_actual:.2f}%) probablemente continuará "
                        "similar en los próximos días. Sin cambios bruscos esperados."),
            "tipo": "info",
        })

    # Persistencia del riesgo (GARCH)
    if mejor == "GARCH(1,1)" and res_mejor is not None:
        params = res_mejor.params
        a = float(params.get("alpha[1]", 0))
        b = float(params.get("beta[1]", 0))
        pers = a + b
        if pers > 0.90:
            msgs.append({
                "titulo": "🟠 Cuando hay riesgo alto, tarda en calmarse",
                "detalle": (f"El riesgo es persistente ({pers:.2f}/1.00). "
                            "Si el mercado se agita, suele seguir agitado durante bastante tiempo."),
                "tipo": "warning",
            })
        else:
            msgs.append({
                "titulo": "🟢 El riesgo se calma con rapidez",
                "detalle": (f"El riesgo es poco persistente ({pers:.2f}/1.00). "
                            "Después de un periodo de agitación, el activo tiende a estabilizarse rápido."),
                "tipo": "success",
            })

    # Efecto apalancamiento (EGARCH)
    r_egarch = resultados.get("EGARCH(1,1)")
    if r_egarch is not None:
        try:
            gamma = float(r_egarch.params.get("gamma[1]", 0))
            if gamma < -0.05:
                msgs.append({
                    "titulo": "🟠 Las caídas generan más nerviosismo que las subidas",
                    "detalle": ("Cuando el activo baja, el riesgo sube más que cuando sube. "
                                "Esto es habitual en acciones y puede indicar mayor fragilidad."),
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

    diag  = diagnosticar(res_mejor)
    fc_df = pronosticar(res_mejor, int(horizon))

    # ── Métricas simples ──────────────────────────────────────
    vol_act  = float(res_mejor.conditional_volatility.iloc[-1])
    vol_med  = float(res_mejor.conditional_volatility.mean())
    vol_pron = float(fc_df["Vol. (%)"].mean())
    nivel    = "🔴 ALTO" if vol_act > vol_med * 1.1 else ("🟢 BAJO" if vol_act < vol_med * 0.9 else "🟡 NORMAL")

    c1, c2, c3 = st.columns(3)
    c1.metric("Riesgo actual",         f"{vol_act:.2f}%",   delta=nivel)
    c2.metric("Riesgo promedio hist.", f"{vol_med:.2f}%")
    c3.metric(f"Riesgo en {int(horizon)} días (estimado)", f"{vol_pron:.2f}%")

    st.markdown("---")

    # ── Generar figuras ───────────────────────────────────────
    _fig_vol  = fig_volatilidad_condicional(res_mejor, r, mejor_n)
    _fig_fc   = fig_pronostico(res_mejor, r, int(horizon), mejor_n)
    msgs      = interpretar(resultados, mejor_n, diag, fc_df, r)

    # ── Gráfico principal: Volatilidad en el tiempo ───────────
    st.markdown("##### ¿Cuándo hay más riesgo?")
    st.caption("Cuando la línea sube, el activo se vuelve más inestable y arriesgado. Cuando baja, es más tranquilo.")
    st.plotly_chart(_fig_vol, use_container_width=True)

    # ── Pronóstico ────────────────────────────────────────────
    st.markdown("##### ¿Cuánto riesgo se espera próximamente?")
    st.caption("La línea punteada muestra el riesgo estimado para los próximos días.")
    st.plotly_chart(_fig_fc, use_container_width=True)

    # ── Análisis técnico avanzado (expander) ──────────────────
    with st.expander("Ver análisis técnico avanzado (modelos y residuos)", expanded=False):
        st.info(f"**Mejor modelo por AIC: {mejor_n}**")
        tabla = tabla_comparacion(resultados)
        st.dataframe(tabla, use_container_width=True, hide_index=True)
        st.plotly_chart(fig_comparacion_aic(resultados), use_container_width=True)
        st.plotly_chart(fig_residuos(diag, mejor_n), use_container_width=True)

    # ── Interpretación humana ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### ¿Qué nos dice el modelo de riesgo?")
    col_a, col_b = st.columns(2)
    for i, m in enumerate(msgs):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")

    # ── Descarga ──────────────────────────────────────────────
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    _metricas = [
        {"label": "Mejor modelo",          "valor": mejor_n},
        {"label": "Riesgo actual",         "valor": f"{vol_act:.3f}%",  "delta": nivel},
        {"label": "Riesgo promedio hist.", "valor": f"{vol_med:.3f}%"},
        {"label": f"Riesgo estimado {int(horizon)}d",
         "valor": f"{vol_pron:.3f}%"},
        {"label": "Residuos normales",     "valor": "Sí" if diag["normal"] else "No"},
        {"label": "JB p-value",            "valor": f"{diag['jb_p']:.4f}"},
    ]
    _df_tabla_comp = tabla_comparacion(resultados)
    _df_fc = fc_df.round(6)

    html_report = generar_html(
        modulo="Módulo 3 — GARCH / Volatilidad",
        ticker=ticker_input,
        periodo=PERIODOS[periodo_sel],
        metricas=_metricas,
        secciones=[
            {"titulo": "¿Cuándo hay más riesgo?",
             "caption": "Cuando la línea sube, el activo se vuelve más inestable.",
             "fig": _fig_vol},
            {"titulo": "¿Cuánto riesgo se espera próximamente?",
             "caption": "La línea punteada muestra el riesgo estimado para los próximos días.",
             "fig": _fig_fc},
        ],
        interpretaciones=msgs,
        tablas=[
            {"titulo": "Comparación de modelos (AIC/BIC)", "df": _df_tabla_comp},
            {"titulo": f"Pronóstico de volatilidad ({int(horizon)} días)", "df": _df_fc},
        ],
    )
    excel_bytes = generar_excel(
        modulo="Módulo 3 — GARCH / Volatilidad",
        ticker=ticker_input,
        metricas=_metricas,
        tablas=[
            {"titulo": "Comparacion modelos",   "df": _df_tabla_comp},
            {"titulo": f"Pronostico {int(horizon)}d", "df": _df_fc},
        ],
        interpretaciones=msgs,
    )
    seccion_descarga(html_report, excel_bytes, ticker_input, "M3_GARCH")
