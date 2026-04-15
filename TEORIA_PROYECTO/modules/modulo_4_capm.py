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
    """Scatter activo vs mercado. Pregunta: ¿Se mueve con el mercado?"""
    ri, rm = bres["ri"], bres["rm"]
    rm_line = np.linspace(rm.min(), rm.max(), 200)
    ri_line = bres["alpha_diario"] + bres["beta"] * rm_line
    beta    = bres["beta"]

    if beta > 1.2:
        desc = f"β = {beta:.2f} → Se mueve MÁS fuerte que el mercado"
    elif beta < 0.8:
        desc = f"β = {beta:.2f} → Se mueve MENOS que el mercado"
    else:
        desc = f"β = {beta:.2f} → Se mueve similar al mercado"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rm, y=ri,
        mode="markers",
        name="Días históricos",
        marker=dict(color="#667eea", size=4, opacity=0.55),
    ))
    fig.add_trace(go.Scatter(
        x=rm_line, y=ri_line,
        mode="lines",
        name="Relación estimada",
        line=dict(color="#FF9800", width=2.5),
    ))
    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.2)", width=1))
    fig.add_vline(x=0, line=dict(color="rgba(255,255,255,0.2)", width=1))

    fig.add_annotation(
        text=desc,
        xref="paper", yref="paper", x=0.02, y=0.97,
        showarrow=False,
        bgcolor="rgba(0,0,0,0.6)",
        bordercolor="#FF9800", borderwidth=1,
        font=dict(size=13, color="#FF9800"),
    )
    fig.update_layout(
        title=dict(
            text=f"¿Cómo se mueve {ticker} vs el mercado ({benchmark})?",
            font=dict(size=15),
        ),
        xaxis_title=f"Cambio del mercado ({benchmark})",
        yaxis_title=f"Cambio del activo ({ticker})",
        height=440,
        legend=dict(orientation="h", y=1.06, bgcolor="rgba(0,0,0,0)"),
        **_DARK,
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
    """Genera señales interpretativas en lenguaje humano."""
    msgs = []
    beta = bres["beta"]
    cl, tipo_cl = clasificar_beta(beta)

    # Comportamiento respecto al mercado
    if beta > 1.2:
        msgs.append({
            "titulo": f"🔴 {ticker} se mueve más fuerte que el mercado",
            "detalle": (f"Cuando el mercado sube 1%, {ticker} sube aproximadamente {beta:.1f}%. "
                        "Pero también cae más cuando el mercado baja. Mayor riesgo y mayor potencial."),
            "tipo": "error",
        })
    elif beta < 0.8:
        msgs.append({
            "titulo": f"🟢 {ticker} es más estable que el mercado",
            "detalle": (f"Cuando el mercado sube 1%, {ticker} sube aproximadamente {beta:.1f}%. "
                        "Cae menos en crisis, pero también sube menos en bonanzas."),
            "tipo": "success",
        })
    else:
        msgs.append({
            "titulo": f"🟡 {ticker} se mueve similar al mercado",
            "detalle": (f"Con una Beta de {beta:.2f}, el activo acompaña al mercado de forma bastante parecida. "
                        "Riesgo y retorno similares al índice."),
            "tipo": "info",
        })

    # Rendimiento extra sobre el mercado (Alpha)
    if bres["alpha_anual"] > 0.02:
        msgs.append({
            "titulo": f"🟢 El activo ha rendido más de lo esperado (+{bres['alpha_anual']:.1%}/año)",
            "detalle": "Ha generado valor adicional por encima de lo que justifica su nivel de riesgo.",
            "tipo": "success",
        })
    elif bres["alpha_anual"] < -0.02:
        msgs.append({
            "titulo": f"🔴 El activo ha rendido menos de lo esperado ({bres['alpha_anual']:.1%}/año)",
            "detalle": "Dado su nivel de riesgo, se esperaba más retorno. No ha compensado el riesgo tomado.",
            "tipo": "error",
        })
    else:
        msgs.append({
            "titulo": "🟡 El retorno está en línea con el riesgo asumido",
            "detalle": "El activo rinde lo que se esperaría para su nivel de exposición al mercado.",
            "tipo": "info",
        })

    # Qué tan dependiente es del mercado
    if bres["r2"] > 0.70:
        msgs.append({
            "titulo": "🟢 Sus movimientos están muy ligados al mercado",
            "detalle": "El activo sigue de cerca al índice. Si el mercado sube, este también. Fácil de predecir.",
            "tipo": "success",
        })
    elif bres["r2"] > 0.40:
        msgs.append({
            "titulo": "🟡 Parte de sus movimientos son propios (no del mercado)",
            "detalle": "No todo lo que hace este activo depende del mercado. Hay factores internos que lo afectan.",
            "tipo": "info",
        })
    else:
        msgs.append({
            "titulo": "🔴 Sus movimientos son poco predecibles por el mercado",
            "detalle": "Este activo tiene mucho riesgo propio. Se mueve por razones internas más que por el mercado general.",
            "tipo": "error",
        })

    # Retorno esperado (simple)
    msgs.append({
        "titulo": f"📈 Retorno anual esperado: {cres['ret_esperado']:+.1%}",
        "detalle": (f"Basado en su nivel de riesgo (Beta {beta:.2f}) y las condiciones actuales del mercado."),
        "tipo": "info",
    })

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

    # ── Tabla resumen simple ──────────────────────────────────
    st.markdown("---")
    filas      = []
    betas_dict = {}
    capm_dict  = {}
    for tk, d in resultados.items():
        bres_ = d["bres"]
        cres_ = d["cres"]
        cl, _ = clasificar_beta(bres_["beta"])
        betas_dict[tk] = bres_["beta"]
        capm_dict[tk]  = cres_["ret_esperado"]
        filas.append({
            "Activo":              tk,
            "¿Más o menos riesgo que el mercado?": cl,
            "Beta":                f"{bres_['beta']:.2f}",
            "Retorno esperado/año":f"{cres_['ret_esperado']:+.1%}",
            "Rendimiento extra":   f"{bres_['alpha_anual']:+.1%}",
        })
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

    # ── Selector de activo ────────────────────────────────────
    st.markdown("---")
    activo_sel = st.selectbox(
        "Ver detalle de:", options=list(resultados.keys()), key="m4_activo_sel",
    )
    d    = resultados[activo_sel]
    bres = d["bres"]
    cres = d["cres"]
    br   = d["br"]

    # Métricas simples
    beta_cl, _ = clasificar_beta(bres["beta"])
    c1, c2, c3 = st.columns(3)
    c1.metric("¿Cómo se mueve?",         beta_cl,
              delta=f"Beta {bres['beta']:.2f}")
    c2.metric("Retorno esperado al año",  f"{cres['ret_esperado']:+.1%}")
    c3.metric("Rendimiento extra (Alpha)",f"{bres['alpha_anual']:+.1%}")

    # ── Generar figuras ───────────────────────────────────────
    _fig_reg = fig_regresion(bres, activo_sel, bench_key)
    msgs     = interpretar(activo_sel, bres, cres, br)

    # ── Gráfico principal: Scatter ────────────────────────────
    st.markdown("##### ¿Se mueve con el mercado?")
    st.caption("Cada punto es un día. La línea naranja muestra la relación entre el mercado y el activo.")
    st.plotly_chart(_fig_reg, use_container_width=True)

    # ── Gráficos avanzados en expander ────────────────────────
    with st.expander("Ver análisis avanzado (SML y Beta en el tiempo)", expanded=False):
        if len(resultados) > 1:
            st.plotly_chart(fig_comparacion_betas(betas_dict), use_container_width=True)
        st.plotly_chart(
            fig_sml(betas_dict, capm_dict, rf, float(rm.mean()) * 252),
            use_container_width=True,
        )
        st.plotly_chart(
            fig_beta_rodante(br, activo_sel, bres["beta"]),
            use_container_width=True,
        )

    # ── Interpretación humana ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### ¿Qué significa esto?")
    col_a, col_b = st.columns(2)
    for i, m in enumerate(msgs):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")

    # ── Descarga ──────────────────────────────────────────────
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    beta_cl_sel, _ = clasificar_beta(bres["beta"])
    _metricas = [
        {"label": "Activo analizado",         "valor": activo_sel},
        {"label": "Beta",                     "valor": f"{bres['beta']:.4f}"},
        {"label": "Tipo de movimiento",       "valor": beta_cl_sel},
        {"label": "Retorno esperado / año",   "valor": f"{cres['ret_esperado']:+.1%}"},
        {"label": "Alpha (rendim. extra)",    "valor": f"{bres['alpha_anual']:+.1%}",
         "delta_tipo": "pos" if bres["alpha_anual"] > 0 else "neg"},
        {"label": "R² (depend. del mercado)", "valor": f"{bres['r2']:.3f}"},
        {"label": "Tasa libre de riesgo",     "valor": f"{rf:.2%}"},
    ]

    # Tabla resumen de todos los activos
    _df_resumen = pd.DataFrame([{
        "Activo":              tk,
        "Beta":                f"{d['bres']['beta']:.4f}",
        "Tipo":                clasificar_beta(d["bres"]["beta"])[0],
        "Retorno esperado":    f"{d['cres']['ret_esperado']:+.1%}",
        "Alpha":               f"{d['bres']['alpha_anual']:+.1%}",
        "R²":                  f"{d['bres']['r2']:.3f}",
        "Correlación":         f"{d['bres']['r']:.3f}",
    } for tk, d in resultados.items()])

    html_report = generar_html(
        modulo="Módulo 4 — CAPM y Beta",
        ticker=", ".join(resultados.keys()),
        periodo=PERIODOS[periodo_sel],
        metricas=_metricas,
        secciones=[
            {"titulo": f"¿Cómo se mueve {activo_sel} vs el mercado?",
             "caption": "Cada punto es un día. La línea naranja muestra la relación mercado–activo.",
             "fig": _fig_reg},
        ],
        interpretaciones=msgs,
        tablas=[{"titulo": "Resumen CAPM — todos los activos", "df": _df_resumen}],
    )
    excel_bytes = generar_excel(
        modulo="Módulo 4 — CAPM y Beta",
        ticker=", ".join(resultados.keys()),
        metricas=_metricas,
        tablas=[{"titulo": "Resumen CAPM", "df": _df_resumen}],
        interpretaciones=msgs,
    )

    # ── Per-ticker: reporte individual por activo ─────────────
    _per_ticker = {}
    for tk, d in resultados.items():
        _fig_reg_tk  = fig_regresion(d["bres"], tk, bench_key)
        _msgs_tk     = interpretar(tk, d["bres"], d["cres"], d["br"])
        _beta_cl_tk, _ = clasificar_beta(d["bres"]["beta"])
        _met_tk = [
            {"label": "Beta",               "valor": f"{d['bres']['beta']:.4f}"},
            {"label": "Tipo movimiento",    "valor": _beta_cl_tk},
            {"label": "Retorno esp./año",   "valor": f"{d['cres']['ret_esperado']:+.1%}"},
            {"label": "Alpha (extra)",      "valor": f"{d['bres']['alpha_anual']:+.1%}",
             "delta_tipo": "pos" if d["bres"]["alpha_anual"] > 0 else "neg"},
            {"label": "R²",                 "valor": f"{d['bres']['r2']:.3f}"},
        ]
        _html_tk = generar_html(
            modulo=f"Módulo 4 — CAPM | {tk}",
            ticker=tk,
            periodo=PERIODOS[periodo_sel],
            metricas=_met_tk,
            secciones=[{"titulo": f"¿Cómo se mueve {tk} vs el mercado?",
                         "caption": "Cada punto es un día. Línea naranja = relación estimada.",
                         "fig": _fig_reg_tk}],
            interpretaciones=_msgs_tk,
            tablas=[{"titulo": "Resumen CAPM todos los activos", "df": _df_resumen}],
        )
        _excel_tk = generar_excel(
            modulo=f"Módulo 4 — CAPM | {tk}",
            ticker=tk,
            metricas=_met_tk,
            tablas=[{"titulo": "Resumen CAPM", "df": _df_resumen}],
            interpretaciones=_msgs_tk,
        )
        _per_ticker[tk] = {"html": _html_tk, "excel": _excel_tk}

    seccion_descarga(html_report, excel_bytes,
                     "_".join(resultados.keys()), "M4_CAPM",
                     per_ticker=_per_ticker)
