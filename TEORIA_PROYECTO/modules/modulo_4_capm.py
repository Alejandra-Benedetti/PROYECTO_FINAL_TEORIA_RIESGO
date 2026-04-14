# =============================================================
# modules/modulo_4_capm.py
# RiskLab USTA — Módulo 4: CAPM y Beta
# =============================================================
# Beta = Cov(r_i, r_m) / Var(r_m)
# CAPM: E(R_i) = R_f + β·(E(R_m) - R_f)
# Tasa libre de riesgo: ^IRX (T-Bill 13s, vía yfinance)
# Gráficos: dispersión + regresión, SML, Beta rodante
# Tabla comparativa multi-activo con clasificación
# =============================================================

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as sp_stats

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────

PERIODOS   = {"1y": "1 año", "2y": "2 años", "5y": "5 años"}
BENCHMARKS = {
    "^GSPC":  "S&P 500",
    "^IXIC":  "NASDAQ",
    "^DJI":   "Dow Jones",
    "^RUT":   "Russell 2000",
}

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

def obtener_tasa_libre_riesgo() -> float:
    """
    Obtiene la tasa libre de riesgo actual desde Yahoo Finance.

    Fuente: ^IRX (U.S. Treasury 13-Week Bill, anualizada en %).
    Convierte de % anual a decimal diario: Rf_d = Rf_a / 252.

    Fallback: 4.5% anual (promedio histórico reciente) si falla la API.
    """
    try:
        tick = yf.Ticker("^IRX")
        hist = tick.history(period="5d")
        if hist.empty:
            raise ValueError("Sin datos ^IRX")
        rf_anual = float(hist["Close"].dropna().iloc[-1]) / 100
        return rf_anual
    except Exception:
        return 0.045      # fallback: 4.5% anual


def descargar_serie(ticker: str, periodo: str) -> pd.Series | None:
    """Descarga precios de cierre ajustados."""
    try:
        df = yf.download(
            ticker, period=periodo,
            auto_adjust=True, progress=False,
        )
        if df is None or df.empty or len(df) < 60:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")
        return df["Close"].squeeze().dropna().rename(ticker)
    except Exception:
        return None


def rendimientos_log(precios: pd.Series) -> pd.Series:
    """r_t = ln(P_t / P_{t-1})"""
    return np.log(precios / precios.shift(1)).dropna()


# ─────────────────────────────────────────────────────────────
# 2. BETA Y REGRESIÓN
# ─────────────────────────────────────────────────────────────

def calcular_beta(r_activo: pd.Series, r_mercado: pd.Series) -> dict:
    """
    Beta y regresión lineal del activo sobre el índice.

    Fórmulas:
      β = Cov(r_i, r_m) / Var(r_m)
      r_i = α + β·r_m + ε     (MCO)

    Returns:
        dict con beta, alpha_diario, alpha_anual, r2, p_value,
              std_err, t_stat, n
    """
    # Alinear fechas
    idx   = r_activo.index.intersection(r_mercado.index)
    ri    = r_activo.loc[idx].values
    rm    = r_mercado.loc[idx].values
    n     = len(ri)

    # Beta por covarianza
    cov_matrix  = np.cov(ri, rm, ddof=1)
    beta_cov    = cov_matrix[0, 1] / cov_matrix[1, 1]

    # Regresión MCO (confirma beta y da alpha, R², p-value)
    slope, intercept, r_val, p_val, std_err = sp_stats.linregress(rm, ri)

    return {
        "beta":         float(slope),
        "beta_cov":     float(beta_cov),
        "alpha_diario": float(intercept),
        "alpha_anual":  float(intercept) * 252,
        "r2":           float(r_val ** 2),
        "r":            float(r_val),
        "p_value":      float(p_val),
        "std_err":      float(std_err),
        "t_stat":       float(slope / std_err),
        "n":            n,
        "ri":           ri,
        "rm":           rm,
        "idx":          idx,
    }


def clasificar_beta(beta: float) -> tuple[str, str]:
    """
    Clasifica el activo según su Beta.

    Retorna: (etiqueta, tipo_alerta)
    """
    if beta > 1.5:
        return "Muy agresivo", "error"
    elif beta > 1.05:
        return "Agresivo",     "warning"
    elif beta >= 0.95:
        return "Neutro",       "info"
    elif beta >= 0.5:
        return "Defensivo",    "success"
    else:
        return "Muy defensivo","success"


# ─────────────────────────────────────────────────────────────
# 3. CAPM
# ─────────────────────────────────────────────────────────────

def capm(beta: float, r_mercado: pd.Series, rf_anual: float) -> dict:
    """
    Calcula el retorno esperado según el CAPM.

    Fórmula:
      E(R_i) = R_f + β · (E(R_m) - R_f)

    donde E(R_m) se estima como el retorno anualizado del benchmark.

    Args:
        beta:      Beta del activo.
        r_mercado: Serie de rendimientos diarios del benchmark.
        rf_anual:  Tasa libre de riesgo anual (decimal).
    """
    rm_anual   = float(r_mercado.mean()) * 252
    prima_merc = rm_anual - rf_anual
    ret_esp    = rf_anual + beta * prima_merc
    treynor    = (ret_esp - rf_anual) / beta if beta != 0 else np.nan

    return {
        "rf":          rf_anual,
        "rm":          rm_anual,
        "prima":       prima_merc,
        "ret_esperado":ret_esp,
        "treynor":     treynor,
    }


# ─────────────────────────────────────────────────────────────
# 4. BETA RODANTE
# ─────────────────────────────────────────────────────────────

def beta_rodante(r_activo: pd.Series, r_mercado: pd.Series,
                 ventana: int = 63) -> pd.Series:
    """
    Beta calculado en ventana móvil (default 63 días ≈ 1 trimestre).

    β_t = Cov_t(r_i, r_m) / Var_t(r_m)
    """
    idx  = r_activo.index.intersection(r_mercado.index)
    ri   = r_activo.loc[idx]
    rm   = r_mercado.loc[idx]

    betas = []
    fechas= []
    for i in range(ventana, len(ri) + 1):
        ri_w = ri.iloc[i - ventana: i].values
        rm_w = rm.iloc[i - ventana: i].values
        cov  = np.cov(ri_w, rm_w, ddof=1)
        b    = cov[0, 1] / cov[1, 1] if cov[1, 1] != 0 else np.nan
        betas.append(b)
        fechas.append(ri.index[i - 1])

    return pd.Series(betas, index=fechas, name="Beta_rodante")


# ─────────────────────────────────────────────────────────────
# 5. TABLA MULTI-ACTIVO
# ─────────────────────────────────────────────────────────────

def tabla_multiactivo(tickers: list[str], r_mercado: pd.Series,
                       rf_anual: float, periodo: str) -> pd.DataFrame:
    """
    Descarga y calcula Beta + CAPM para múltiples activos.
    """
    filas = []
    for tk in tickers:
        precios = descargar_serie(tk, periodo)
        if precios is None:
            filas.append({"Ticker": tk, "Beta": "—", "Clasif.": "—",
                           "Ret. Esperado": "—", "Alpha Anual": "—",
                           "R²": "—", "p-value": "—"})
            continue
        ri = rendimientos_log(precios)
        b  = calcular_beta(ri, r_mercado)
        c  = capm(b["beta"], r_mercado, rf_anual)
        cl, _ = clasificar_beta(b["beta"])
        filas.append({
            "Ticker":        tk,
            "Beta":          f"{b['beta']:.4f}",
            "Clasif.":       cl,
            "Ret. Esperado": f"{c['ret_esperado']:+.2%}",
            "Alpha Anual":   f"{b['alpha_anual']:+.2%}",
            "R²":            f"{b['r2']:.4f}",
            "p-value":       f"{b['p_value']:.4f}",
        })
    return pd.DataFrame(filas)


# ─────────────────────────────────────────────────────────────
# 6. GRÁFICOS
# ─────────────────────────────────────────────────────────────

def fig_regresion(bres: dict, ticker: str, benchmark: str) -> go.Figure:
    """Scatter activo vs mercado con línea de regresión (MCO)."""
    ri, rm = bres["ri"], bres["rm"]
    rm_line = np.linspace(rm.min(), rm.max(), 200)
    ri_line = bres["alpha_diario"] + bres["beta"] * rm_line

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rm, y=ri,
        mode="markers",
        name="Rendimientos",
        marker=dict(color="#667eea", size=4, opacity=0.55),
    ))
    fig.add_trace(go.Scatter(
        x=rm_line, y=ri_line,
        mode="lines",
        name=f"Regresión β={bres['beta']:.4f}",
        line=dict(color="#FF9800", width=2.5),
    ))
    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.2)", width=1))
    fig.add_vline(x=0, line=dict(color="rgba(255,255,255,0.2)", width=1))

    # Anotación
    fig.add_annotation(
        text=(f"β = {bres['beta']:.4f}   α = {bres['alpha_anual']:+.2%}/año"
              f"   R² = {bres['r2']:.4f}   p = {bres['p_value']:.4f}"),
        xref="paper", yref="paper", x=0.02, y=0.97,
        showarrow=False, bgcolor="rgba(0,0,0,0.5)",
        bordercolor="#667eea", borderwidth=1,
        font=dict(size=11),
    )
    fig.update_layout(
        title=f"{ticker} vs {benchmark} — Regresión CAPM",
        xaxis_title=f"Rendimiento {benchmark}",
        yaxis_title=f"Rendimiento {ticker}",
        height=440, **_DARK,
    )
    return fig


def fig_sml(betas_dict: dict, capm_dict: dict,
             rf: float, rm: float) -> go.Figure:
    """
    Security Market Line (SML): β en X, E(R) en Y.
    Muestra si los activos están sobre o subvalorados.
    """
    beta_range = np.linspace(-0.2, max(2.5, max(betas_dict.values()) + 0.3), 200)
    sml        = rf + beta_range * (rm - rf)

    fig = go.Figure()
    # SML
    fig.add_trace(go.Scatter(
        x=beta_range, y=sml * 100,
        name="SML (E[R] = Rf + β·Prima)",
        line=dict(color="#FF9800", width=2),
        mode="lines",
    ))
    # Activos
    colores_cl = {
        "Muy agresivo": "#EF5350",
        "Agresivo":     "#FF9800",
        "Neutro":       "#FDD835",
        "Defensivo":    "#26a69a",
        "Muy defensivo":"#42A5F5",
    }
    for ticker, beta_v in betas_dict.items():
        ret_esp = capm_dict[ticker]
        cl, _   = clasificar_beta(beta_v)
        fig.add_trace(go.Scatter(
            x=[beta_v], y=[ret_esp * 100],
            mode="markers+text",
            name=ticker,
            marker=dict(color=colores_cl.get(cl, "#667eea"), size=12),
            text=[ticker], textposition="top center",
            textfont=dict(size=11),
        ))
    # Líneas de referencia
    fig.add_hline(y=rf * 100, line=dict(color="rgba(255,255,255,0.3)",
                  dash="dot", width=1), annotation_text=f"Rf={rf:.2%}")
    fig.add_vline(x=1.0,      line=dict(color="rgba(255,255,255,0.2)",
                  dash="dot", width=1), annotation_text="β=1")

    fig.update_layout(
        title="Security Market Line (SML) — Posición de Activos",
        xaxis_title="Beta (β)",
        yaxis_title="Retorno Esperado (%)",
        height=420,
        legend=dict(orientation="v", x=1.01, y=1),
        **_DARK,
    )
    return fig


def fig_beta_rodante(br: pd.Series, ticker: str,
                      beta_estatico: float) -> go.Figure:
    """Beta rodante en ventana de 63 días."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=br.index, y=br.values,
        name="β rodante (63d)",
        line=dict(color="#667eea", width=1.8),
        fill="tozeroy", fillcolor="rgba(102,126,234,0.10)",
    ))
    fig.add_hline(y=beta_estatico,
                  line=dict(color="#FF9800", dash="dash", width=1.5),
                  annotation_text=f"β estático = {beta_estatico:.4f}",
                  annotation_position="right")
    fig.add_hline(y=1.0,
                  line=dict(color="rgba(255,255,255,0.3)", dash="dot", width=1),
                  annotation_text="β = 1")
    fig.update_layout(
        title=f"{ticker} — Beta Rodante (ventana 63 días)",
        xaxis_title="Fecha", yaxis_title="Beta",
        height=340, **_DARK,
    )
    return fig


def fig_comparacion_betas(betas_dict: dict) -> go.Figure:
    """Barras horizontales con Beta de cada activo y clasificación."""
    tickers = list(betas_dict.keys())
    betas   = [betas_dict[t] for t in tickers]
    colores = []
    for b in betas:
        cl, _ = clasificar_beta(b)
        colores.append({
            "Muy agresivo": "#EF5350",
            "Agresivo":     "#FF9800",
            "Neutro":       "#FDD835",
            "Defensivo":    "#26a69a",
            "Muy defensivo":"#42A5F5",
        }.get(cl, "#667eea"))

    fig = go.Figure(go.Bar(
        x=betas, y=tickers,
        orientation="h",
        marker_color=colores,
        opacity=0.85,
        text=[f"{b:.4f}" for b in betas],
        textposition="outside",
    ))
    fig.add_vline(x=1.0, line=dict(color="rgba(255,255,255,0.4)",
                  dash="dash", width=1.5), annotation_text="β=1")
    fig.update_layout(
        title="Comparación de Betas",
        xaxis_title="Beta", yaxis_title="",
        height=max(280, len(tickers) * 50),
        **_DARK,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 7. INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

def interpretar(ticker: str, bres: dict, cres: dict,
                br: pd.Series) -> list[dict]:
    """Genera señales interpretativas para el CAPM del activo."""
    msgs  = []
    beta  = bres["beta"]
    cl, tipo_cl = clasificar_beta(beta)

    # Beta y clasificación
    msgs.append({
        "titulo":  f"📊 Beta = {beta:.4f} — Activo {cl}",
        "detalle": (
            f"Por cada 1% de movimiento del mercado, {ticker} se mueve {beta:.2f}%. "
            + ("Mayor volatilidad que el índice." if beta > 1
               else "Menor volatilidad que el índice." if beta < 1
               else "Mueve igual que el índice.")
        ),
        "tipo": tipo_cl,
    })

    # Alpha de Jensen
    if bres["alpha_anual"] > 0.02:
        msgs.append({"titulo": f"🟢 Alpha positivo: {bres['alpha_anual']:+.2%}/año",
                     "detalle": "El activo genera retorno superior al predicho por el CAPM (valor agregado).",
                     "tipo": "success"})
    elif bres["alpha_anual"] < -0.02:
        msgs.append({"titulo": f"🔴 Alpha negativo: {bres['alpha_anual']:+.2%}/año",
                     "detalle": "El activo destruye valor ajustado por riesgo.",
                     "tipo": "error"})
    else:
        msgs.append({"titulo": f"🟡 Alpha ≈ 0: {bres['alpha_anual']:+.2%}/año",
                     "detalle": "El retorno es consistente con lo que predice el CAPM.",
                     "tipo": "info"})

    # R² — calidad del ajuste
    if bres["r2"] > 0.70:
        msgs.append({"titulo": f"🟢 Alta correlación con el mercado (R² = {bres['r2']:.4f})",
                     "detalle": "El riesgo sistemático explica la mayor parte de la variabilidad del activo.",
                     "tipo": "success"})
    elif bres["r2"] > 0.40:
        msgs.append({"titulo": f"🟡 Correlación moderada (R² = {bres['r2']:.4f})",
                     "detalle": "Existe componente idiosincrático significativo.",
                     "tipo": "info"})
    else:
        msgs.append({"titulo": f"🔴 Baja correlación (R² = {bres['r2']:.4f})",
                     "detalle": "El riesgo sistemático explica poco. Alto riesgo idiosincrático.",
                     "tipo": "error"})

    # Retorno esperado
    msgs.append({"titulo": f"📈 Retorno esperado CAPM: {cres['ret_esperado']:+.2%}/año",
                 "detalle": (f"Rf = {cres['rf']:.2%}  |  Prima de mercado = {cres['prima']:+.2%}  "
                             f"|  E[Rm] = {cres['rm']:+.2%}"),
                 "tipo": "info"})

    # Beta rodante — estabilidad
    br_clean = br.dropna()
    if len(br_clean) > 10:
        std_beta = float(br_clean.std())
        if std_beta > 0.3:
            msgs.append({"titulo": f"🟠 Beta inestable (σ_β = {std_beta:.3f})",
                         "detalle": "La exposición al mercado fluctúa mucho. El CAPM estático puede ser impreciso.",
                         "tipo": "warning"})
        else:
            msgs.append({"titulo": f"🟢 Beta estable (σ_β = {std_beta:.3f})",
                         "detalle": "La exposición al mercado es consistente. El CAPM estático es confiable.",
                         "tipo": "success"})

    return msgs


# ─────────────────────────────────────────────────────────────
# 8. FUNCIÓN STREAMLIT
# ─────────────────────────────────────────────────────────────

def contenido_capm():
    """Módulo 4 completo renderizado dentro del modal de RiskLab."""

    # ── Controles ─────────────────────────────────────────────
    col_t, col_m, col_p = st.columns([2, 1.5, 1])
    with col_t:
        raw = st.text_input(
            "Tickers (separados por coma):",
            value=st.session_state.get("m4_tickers", "AAPL, MSFT, TSLA"),
            placeholder="Ej: AAPL, TSLA, NVDA",
            key="m4_tickers_input",
        )
    with col_m:
        bench_key = st.selectbox(
            "Benchmark:",
            options=list(BENCHMARKS.keys()),
            format_func=lambda k: f"{k} — {BENCHMARKS[k]}",
            key="m4_bench",
        )
    with col_p:
        periodo_sel = st.selectbox(
            "Periodo:",
            options=list(PERIODOS.keys()),
            index=list(PERIODOS.keys()).index(
                st.session_state.get("m4_periodo", "2y")
            ),
            format_func=lambda k: PERIODOS[k],
            key="m4_periodo_sel",
        )

    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    if not tickers:
        st.warning("Ingresa al menos un ticker.")
        return

    btn = st.button("Calcular CAPM y Beta", type="primary",
                    use_container_width=True, key="m4_btn")

    cache_key = f"m4_{'-'.join(tickers)}_{bench_key}_{periodo_sel}"

    if btn or cache_key not in st.session_state:
        with st.spinner("Descargando datos y calculando..."):
            # Benchmark
            p_bench = descargar_serie(bench_key, periodo_sel)
            if p_bench is None:
                st.error(f"No se pudo descargar el benchmark {bench_key}.")
                return
            rm = rendimientos_log(p_bench)

            # Tasa libre de riesgo
            rf = obtener_tasa_libre_riesgo()

            # Calcular para cada activo
            resultados = {}
            for tk in tickers:
                p = descargar_serie(tk, periodo_sel)
                if p is None:
                    st.warning(f"Sin datos para {tk}, se omite.")
                    continue
                ri   = rendimientos_log(p)
                bres = calcular_beta(ri, rm)
                cres = capm(bres["beta"], rm, rf)
                br   = beta_rodante(ri, rm)
                resultados[tk] = {"bres": bres, "cres": cres, "br": br, "ri": ri}

        if not resultados:
            st.error("No se pudo calcular ningún activo.")
            return

        st.session_state[cache_key] = {
            "resultados": resultados, "rm": rm, "rf": rf,
        }
        st.session_state["m4_tickers"]  = raw
        st.session_state["m4_periodo"]  = periodo_sel

    datos = st.session_state.get(cache_key)
    if datos is None:
        st.info("Presiona **Calcular CAPM y Beta** para iniciar.")
        return

    resultados  = datos["resultados"]
    rm          = datos["rm"]
    rf          = datos["rf"]
    primer_tk   = list(resultados.keys())[0]

    # ── Tasa libre de riesgo ──────────────────────────────────
    st.info(f"**Tasa libre de riesgo (^IRX — T-Bill 13s):** {rf:.4%} anual")

    # ── Fórmulas ──────────────────────────────────────────────
    with st.expander("Fórmulas del modelo CAPM", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Beta**")
            st.latex(r"\beta = \frac{\text{Cov}(r_i, r_m)}{\text{Var}(r_m)}")
        with c2:
            st.markdown("**Regresión MCO**")
            st.latex(r"r_i = \alpha + \beta \cdot r_m + \varepsilon")
        with c3:
            st.markdown("**CAPM**")
            st.latex(r"E(R_i) = R_f + \beta\bigl(E(R_m) - R_f\bigr)")

    # ── Tabla comparativa multi-activo ────────────────────────
    st.markdown("---")
    st.markdown("#### Tabla Resumen — Multi-Activo")
    filas = []
    betas_dict = {}
    capm_dict  = {}
    for tk, d in resultados.items():
        bres = d["bres"]
        cres = d["cres"]
        cl, _ = clasificar_beta(bres["beta"])
        betas_dict[tk] = bres["beta"]
        capm_dict[tk]  = cres["ret_esperado"]
        filas.append({
            "Activo":         tk,
            "Beta":           f"{bres['beta']:.4f}",
            "Clasificación":  cl,
            "Ret. Esperado":  f"{cres['ret_esperado']:+.2%}",
            "Alpha (Jensen)": f"{bres['alpha_anual']:+.2%}",
            "R²":             f"{bres['r2']:.4f}",
            "p-value":        f"{bres['p_value']:.4f}",
            "n":              bres["n"],
        })
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

    # ── Gráfico de comparación de betas ──────────────────────
    if len(resultados) > 1:
        st.plotly_chart(fig_comparacion_betas(betas_dict),
                        use_container_width=True)

    # ── Security Market Line ──────────────────────────────────
    st.plotly_chart(
        fig_sml(betas_dict, capm_dict,
                rf, float(rm.mean()) * 252),
        use_container_width=True,
    )

    # ── Análisis detallado por activo ─────────────────────────
    st.markdown("---")
    activo_sel = st.selectbox(
        "Ver análisis detallado de:",
        options=list(resultados.keys()),
        key="m4_activo_sel",
    )
    d    = resultados[activo_sel]
    bres = d["bres"]
    cres = d["cres"]
    br   = d["br"]

    # Métricas
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Beta",         f"{bres['beta']:.4f}")
    c2.metric("Alpha/año",    f"{bres['alpha_anual']:+.2%}")
    c3.metric("R²",           f"{bres['r2']:.4f}")
    c4.metric("Ret. Esperado",f"{cres['ret_esperado']:+.2%}")
    c5.metric("Treynor",      f"{cres['treynor']:.4f}")

    # Regresión
    st.plotly_chart(
        fig_regresion(bres, activo_sel, bench_key),
        use_container_width=True,
    )

    # Beta rodante
    st.plotly_chart(
        fig_beta_rodante(br, activo_sel, bres["beta"]),
        use_container_width=True,
    )

    # ── Discusión teórica ─────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Marco Teórico")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.error(
            "**🔴 Riesgo Sistemático (β)**  \n"
            "- No se puede eliminar con diversificación.  \n"
            "- Depende del mercado: recesiones, tasas, inflación.  \n"
            "- El CAPM **solo remunera** este riesgo."
        )
    with col_r2:
        st.success(
            "**🟢 Riesgo No Sistemático (idiosincrático)**  \n"
            "- Específico del activo: gestión, producto, sector.  \n"
            "- Se elimina con diversificación (≥15–20 activos).  \n"
            "- El CAPM **no remunera** este riesgo."
        )
    st.info(
        "**Supuestos del CAPM:** mercados eficientes, inversores racionales, "
        "sin costos de transacción, activos perfectamente divisibles, "
        "horizonte de un periodo, expectativas homogéneas."
    )

    # ── Interpretación automática ─────────────────────────────
    st.markdown("---")
    st.markdown("#### Interpretación Automática")
    msgs = interpretar(activo_sel, bres, cres, br)
    col_a, col_b = st.columns(2)
    for i, m in enumerate(msgs):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")
