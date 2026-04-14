# =============================================================
# modules/modulo_5_var.py
# RiskLab USTA — Módulo 5: VaR y CVaR
# =============================================================
# Métodos: Paramétrico, Histórico, Monte Carlo (≥10,000 sims)
# Expected Shortfall (CVaR) como medida complementaria
# Backtesting con Test de Kupiec (LR-uc)
# Visualización: distribución + líneas VaR/CVaR (Plotly)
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

PERIODOS = {"6mo": "6 meses", "1y": "1 año", "2y": "2 años", "5y": "5 años"}

NIVELES = [0.90, 0.95, 0.99]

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

def descargar_close(ticker: str, periodo: str = "2y") -> pd.Series | None:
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
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def rendimientos_log(precios: pd.Series) -> pd.Series:
    """r_t = ln(P_t / P_{t-1})"""
    return np.log(precios / precios.shift(1)).dropna()


# ─────────────────────────────────────────────────────────────
# 2. VaR PARAMÉTRICO
# ─────────────────────────────────────────────────────────────

def var_parametrico(r: pd.Series, confidence: float = 0.95) -> dict:
    """
    VaR y CVaR paramétrico asumiendo distribución normal.

    Fórmulas:
      VaR_param  = μ + σ · z_α         (z_α = cuantil normal)
      CVaR_param = μ - σ · φ(z_α)/(1-α)

    donde φ es la densidad normal estándar.

    Args:
        r:          Serie de rendimientos diarios.
        confidence: Nivel de confianza (0.90, 0.95, 0.99).

    Returns:
        dict con VaR, CVaR diarios y anualizados.
    """
    alpha = 1 - confidence
    mu    = float(r.mean())
    sig   = float(r.std(ddof=1))
    z     = sp_stats.norm.ppf(alpha)

    var_d   = -(mu + sig * z)
    cvar_d  = -(mu - sig * sp_stats.norm.pdf(z) / alpha)

    return {
        "metodo":    "Paramétrico",
        "confianza": confidence,
        "VaR_d":     var_d,
        "CVaR_d":    cvar_d,
        "VaR_a":     var_d  * np.sqrt(252),
        "CVaR_a":    cvar_d * np.sqrt(252),
        "mu":        mu,
        "sigma":     sig,
        "z_alpha":   z,
    }


# ─────────────────────────────────────────────────────────────
# 3. VaR HISTÓRICO
# ─────────────────────────────────────────────────────────────

def var_historico(r: pd.Series, confidence: float = 0.95) -> dict:
    """
    VaR y CVaR histórico (no paramétrico).

    Fórmula:
      VaR_hist  = -cuantil(r, 1-α)
      CVaR_hist = -E[r | r ≤ -VaR]   (media de la cola izquierda)

    No asume distribución → captura colas pesadas reales.
    """
    alpha  = 1 - confidence
    var_d  = float(-np.quantile(r, alpha))
    mascara= r <= -var_d
    cvar_d = float(-r[mascara].mean()) if mascara.any() else var_d

    return {
        "metodo":    "Histórico",
        "confianza": confidence,
        "VaR_d":     var_d,
        "CVaR_d":    cvar_d,
        "VaR_a":     var_d  * np.sqrt(252),
        "CVaR_a":    cvar_d * np.sqrt(252),
    }


# ─────────────────────────────────────────────────────────────
# 4. VaR MONTE CARLO
# ─────────────────────────────────────────────────────────────

def var_montecarlo(r: pd.Series, confidence: float = 0.95,
                   n_sims: int = 50_000) -> dict:
    """
    VaR y CVaR por simulación Monte Carlo.

    Procedimiento:
      1. Estimar μ y σ de los rendimientos históricos.
      2. Simular n_sims rendimientos ~ N(μ, σ).
      3. VaR_MC  = -cuantil(simulaciones, 1-α).
      4. CVaR_MC = -E[sim | sim ≤ -VaR_MC].

    Args:
        n_sims: Número de simulaciones (mínimo 10,000).
    """
    rng    = np.random.default_rng(seed=42)
    mu     = float(r.mean())
    sig    = float(r.std(ddof=1))

    sims   = rng.normal(loc=mu, scale=sig, size=n_sims)

    alpha  = 1 - confidence
    var_d  = float(-np.quantile(sims, alpha))
    mascara= sims <= -var_d
    cvar_d = float(-sims[mascara].mean()) if mascara.any() else var_d

    return {
        "metodo":    "Monte Carlo",
        "confianza": confidence,
        "VaR_d":     var_d,
        "CVaR_d":    cvar_d,
        "VaR_a":     var_d  * np.sqrt(252),
        "CVaR_a":    cvar_d * np.sqrt(252),
        "n_sims":    n_sims,
        "sims":      sims,        # se usa en gráficos
    }


# ─────────────────────────────────────────────────────────────
# 5. TABLA COMPARATIVA
# ─────────────────────────────────────────────────────────────

def tabla_comparativa(r: pd.Series, niveles: list[float] = None) -> pd.DataFrame:
    """
    Genera tabla completa: 3 métodos × N niveles de confianza.
    """
    if niveles is None:
        niveles = NIVELES
    filas = []
    for conf in niveles:
        for fn in [var_parametrico, var_historico]:
            d = fn(r, conf)
            filas.append({
                "Método":      d["metodo"],
                "Confianza":   f"{conf:.0%}",
                "VaR Diario":  f"{d['VaR_d']:+.4%}",
                "CVaR Diario": f"{d['CVaR_d']:+.4%}",
                "VaR Anual":   f"{d['VaR_a']:+.4%}",
                "CVaR Anual":  f"{d['CVaR_a']:+.4%}",
            })
        d_mc = var_montecarlo(r, conf, n_sims=50_000)
        filas.append({
            "Método":      f"Monte Carlo ({d_mc['n_sims']:,})",
            "Confianza":   f"{conf:.0%}",
            "VaR Diario":  f"{d_mc['VaR_d']:+.4%}",
            "CVaR Diario": f"{d_mc['CVaR_d']:+.4%}",
            "VaR Anual":   f"{d_mc['VaR_a']:+.4%}",
            "CVaR Anual":  f"{d_mc['CVaR_a']:+.4%}",
        })
    return pd.DataFrame(filas)


# ─────────────────────────────────────────────────────────────
# 6. BACKTESTING — TEST DE KUPIEC (LR-uc)
# ─────────────────────────────────────────────────────────────

def backtesting_kupiec(r: pd.Series, var_d: float,
                        confidence: float = 0.95) -> dict:
    """
    Test de Kupiec (Likelihood Ratio — Unconditional Coverage).

    H0: La frecuencia de violaciones es consistente con el nivel α.

    Estadístico LR-uc:
      LR = -2·ln[ α^x · (1-α)^(T-x) / (x/T)^x · (1-x/T)^(T-x) ]
      LR ~ χ²(1) bajo H0.

    Args:
        r:          Rendimientos históricos (fuera de muestra).
        var_d:      VaR diario (positivo, representa pérdida).
        confidence: Nivel de confianza usado para estimar el VaR.
    """
    alpha        = 1 - confidence
    T            = len(r)
    violaciones  = (r < -var_d).sum()
    x            = int(violaciones)
    p_obs        = x / T if T > 0 else 0

    if x == 0 or x == T:
        return {
            "T": T, "violaciones": x, "p_obs": p_obs,
            "lr_stat": np.nan, "p_value": np.nan,
            "rechaza": False, "advertencia": "Sin suficientes violaciones para calcular LR.",
        }

    # Log-likelihood ratio
    lr = -2 * (
        x * np.log(alpha / p_obs) +
        (T - x) * np.log((1 - alpha) / (1 - p_obs))
    )
    p_val   = float(1 - sp_stats.chi2.cdf(lr, df=1))
    rechaza = p_val < 0.05

    return {
        "T":           T,
        "violaciones": x,
        "p_obs":       p_obs,
        "p_esperadas": alpha * T,
        "lr_stat":     float(lr),
        "p_value":     p_val,
        "rechaza":     rechaza,
    }


# ─────────────────────────────────────────────────────────────
# 7. GRÁFICOS
# ─────────────────────────────────────────────────────────────

def fig_distribucion_var(r: pd.Series, conf: float,
                          ticker: str) -> go.Figure:
    """
    Histograma de rendimientos + curva normal + líneas VaR/CVaR
    para los tres métodos al nivel de confianza seleccionado.
    """
    vp = var_parametrico(r, conf)
    vh = var_historico(r,   conf)
    vm = var_montecarlo(r,  conf, n_sims=50_000)

    mu, sig = r.mean(), r.std()
    x_n     = np.linspace(r.min() - sig, r.max() + sig, 400)
    y_n     = sp_stats.norm.pdf(x_n, mu, sig)
    kde     = sp_stats.gaussian_kde(r)

    fig = go.Figure()

    # Histograma
    fig.add_trace(go.Histogram(
        x=r.values, nbinsx=70,
        histnorm="probability density",
        name="Rendimientos",
        marker_color="#667eea", opacity=0.60,
    ))
    # Normal teórica
    fig.add_trace(go.Scatter(
        x=x_n, y=y_n, name="Normal",
        line=dict(color="#FF9800", width=1.8, dash="dot"),
    ))
    # KDE empírica
    fig.add_trace(go.Scatter(
        x=x_n, y=kde(x_n), name="KDE",
        line=dict(color="#26a69a", width=1.8),
    ))

    # Cola izquierda rellena (zona de pérdida)
    x_tail = x_n[x_n <= -vp["VaR_d"]]
    y_tail = kde(x_tail)
    fig.add_trace(go.Scatter(
        x=np.concatenate([x_tail, x_tail[::-1]]),
        y=np.concatenate([y_tail, np.zeros_like(y_tail)]),
        fill="toself", fillcolor="rgba(239,83,80,0.20)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"Zona pérdida >{conf:.0%}",
        showlegend=True,
    ))

    # Líneas VaR
    for val, nombre, color, dash in [
        (-vp["VaR_d"], f"VaR Param {conf:.0%}", "#EF5350", "solid"),
        (-vh["VaR_d"], f"VaR Hist  {conf:.0%}", "#FF9800", "dash"),
        (-vm["VaR_d"], f"VaR MC    {conf:.0%}", "#AB47BC", "dot"),
    ]:
        fig.add_vline(x=val, line=dict(color=color, width=1.8, dash=dash),
                      annotation_text=nombre, annotation_position="top right",
                      annotation_font_size=10)

    # Línea CVaR paramétrico
    fig.add_vline(x=-vp["CVaR_d"],
                  line=dict(color="#FF1744", width=1.5, dash="dashdot"),
                  annotation_text=f"CVaR {conf:.0%}", annotation_position="top left",
                  annotation_font_size=10)

    fig.update_layout(
        title=f"{ticker} — Distribución de Rendimientos con VaR/CVaR ({conf:.0%})",
        xaxis_title="Rendimiento diario",
        yaxis_title="Densidad",
        height=420,
        legend=dict(orientation="h", y=1.02, x=0),
        **_DARK,
    )
    return fig


def fig_montecarlo(vm: dict, conf: float) -> go.Figure:
    """Histograma de las simulaciones Monte Carlo con líneas VaR y CVaR."""
    sims = vm["sims"]
    x_n  = np.linspace(sims.min(), sims.max(), 300)
    mu, sig = sims.mean(), sims.std()
    y_n  = sp_stats.norm.pdf(x_n, mu, sig)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=sims, nbinsx=100,
        histnorm="probability density",
        name=f"Simulaciones ({vm['n_sims']:,})",
        marker_color="#9C27B0", opacity=0.55,
    ))
    fig.add_trace(go.Scatter(
        x=x_n, y=y_n, name="Normal teórica",
        line=dict(color="#FF9800", width=1.8, dash="dot"),
    ))
    fig.add_vline(x=-vm["VaR_d"],
                  line=dict(color="#EF5350", width=2),
                  annotation_text=f"VaR MC {conf:.0%}",
                  annotation_position="top right")
    fig.add_vline(x=-vm["CVaR_d"],
                  line=dict(color="#FF1744", width=2, dash="dash"),
                  annotation_text=f"CVaR MC {conf:.0%}",
                  annotation_position="top left")

    fig.update_layout(
        title=f"Monte Carlo — {vm['n_sims']:,} Simulaciones",
        xaxis_title="Rendimiento simulado",
        yaxis_title="Densidad",
        height=380,
        **_DARK,
    )
    return fig


def fig_backtesting(r: pd.Series, var_d: float,
                     conf: float, ticker: str) -> go.Figure:
    """Serie histórica de rendimientos con violaciones de VaR marcadas."""
    violaciones = r[r < -var_d]
    no_viol     = r[r >= -var_d]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=r.index, y=r.values,
        name="Rendimientos",
        line=dict(color="#667eea", width=1),
        mode="lines",
    ))
    fig.add_trace(go.Scatter(
        x=violaciones.index, y=violaciones.values,
        name=f"Violaciones VaR ({len(violaciones)})",
        mode="markers",
        marker=dict(color="#EF5350", size=6, symbol="circle"),
    ))
    fig.add_hline(y=-var_d,
                  line=dict(color="#EF5350", width=1.5, dash="dash"),
                  annotation_text=f"VaR {conf:.0%}",
                  annotation_position="right")

    fig.update_layout(
        title=f"{ticker} — Backtesting VaR ({conf:.0%}) · Test de Kupiec",
        xaxis_title="Fecha",
        yaxis_title="Rendimiento",
        height=360,
        legend=dict(orientation="h", y=1.02),
        **_DARK,
    )
    return fig


def fig_comparacion_metodos(r: pd.Series) -> go.Figure:
    """Barras comparando VaR diario de los 3 métodos × 3 niveles."""
    metodos = ["Paramétrico", "Histórico", "Monte Carlo"]
    colores = ["#667eea", "#26a69a", "#AB47BC"]
    niveles = [0.90, 0.95, 0.99]

    fig = go.Figure()
    for metodo, color in zip(metodos, colores):
        vars_d = []
        for conf in niveles:
            if metodo == "Paramétrico":
                d = var_parametrico(r, conf)
            elif metodo == "Histórico":
                d = var_historico(r, conf)
            else:
                d = var_montecarlo(r, conf, n_sims=20_000)
            vars_d.append(d["VaR_d"] * 100)

        fig.add_trace(go.Bar(
            name=metodo,
            x=[f"{n:.0%}" for n in niveles],
            y=vars_d,
            marker_color=color,
            opacity=0.85,
            text=[f"{v:.3f}%" for v in vars_d],
            textposition="outside",
        ))

    fig.update_layout(
        title="Comparación VaR Diario (%) — 3 Métodos × 3 Niveles",
        xaxis_title="Nivel de confianza",
        yaxis_title="VaR (%)",
        barmode="group", height=360,
        legend=dict(orientation="h", y=1.02),
        **_DARK,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# 8. INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

def interpretar(r: pd.Series, vp: dict, vh: dict, vm: dict,
                kupiec: dict, conf: float) -> list[dict]:
    """Genera diagnóstico automático sobre el riesgo del activo."""
    msgs = []

    # Magnitud del VaR
    var_ref = vp["VaR_d"]
    if var_ref > 0.04:
        msgs.append({"titulo": f"🔴 VaR muy alto: {var_ref:.2%}/día",
                     "detalle": "Activo de alto riesgo. Se puede perder más del 4% diario con baja probabilidad.",
                     "tipo": "error"})
    elif var_ref > 0.02:
        msgs.append({"titulo": f"🟠 VaR moderado-alto: {var_ref:.2%}/día",
                     "detalle": "Nivel de riesgo por encima de la media del mercado.",
                     "tipo": "warning"})
    else:
        msgs.append({"titulo": f"🟢 VaR controlado: {var_ref:.2%}/día",
                     "detalle": "Nivel de riesgo dentro de parámetros normales.",
                     "tipo": "success"})

    # CVaR vs VaR (ratio de cola)
    ratio = vp["CVaR_d"] / vp["VaR_d"] if vp["VaR_d"] > 0 else 1
    if ratio > 1.4:
        msgs.append({"titulo": f"🔴 Riesgo de cola extremo (CVaR/VaR = {ratio:.2f})",
                     "detalle": "Las pérdidas más allá del VaR son severamente mayores. Cola muy pesada.",
                     "tipo": "error"})
    else:
        msgs.append({"titulo": f"🟡 Cola moderada (CVaR/VaR = {ratio:.2f})",
                     "detalle": "Las pérdidas extremas no superan excesivamente el VaR.",
                     "tipo": "info"})

    # Concordancia entre métodos
    dif = abs(vp["VaR_d"] - vh["VaR_d"])
    if dif > 0.005:
        msgs.append({"titulo": "🟠 Divergencia entre métodos",
                     "detalle": (f"Param: {vp['VaR_d']:.4%} vs Hist: {vh['VaR_d']:.4%}. "
                                 "Los rendimientos no siguen distribución normal. Preferir el histórico."),
                     "tipo": "warning"})
    else:
        msgs.append({"titulo": "🟢 Métodos consistentes",
                     "detalle": f"Param y Histórico difieren en menos del 0.5%. Buena convergencia.",
                     "tipo": "success"})

    # VaR anualizado
    msgs.append({"titulo": f"📅 VaR anualizado ({conf:.0%}): {vp['VaR_a']:.2%}",
                 "detalle": (f"Escala √252. Pérdida máxima esperada en un año con {conf:.0%} "
                             f"de confianza: {vp['VaR_a']:.2%} del capital invertido."),
                 "tipo": "info"})

    # Backtesting Kupiec
    if not np.isnan(kupiec.get("p_value", np.nan)):
        if kupiec["rechaza"]:
            msgs.append({"titulo": "🔴 Backtesting: VaR subestima el riesgo",
                         "detalle": (f"Kupiec p-value = {kupiec['p_value']:.4f} < 0.05. "
                                     f"{kupiec['violaciones']} violaciones observadas "
                                     f"(esperadas: {kupiec['p_esperadas']:.1f})."),
                         "tipo": "error"})
        else:
            msgs.append({"titulo": "🟢 Backtesting: VaR es válido",
                         "detalle": (f"Kupiec p-value = {kupiec['p_value']:.4f} ≥ 0.05. "
                                     f"Frecuencia de violaciones consistente con el modelo."),
                         "tipo": "success"})

    return msgs


# ─────────────────────────────────────────────────────────────
# 9. FUNCIÓN STREAMLIT
# ─────────────────────────────────────────────────────────────

def contenido_var_cvar():
    """Módulo 5 completo renderizado dentro del modal de RiskLab."""

    # ── Controles ─────────────────────────────────────────────
    col_t, col_p, col_c, col_s = st.columns([2, 1, 1, 1])
    with col_t:
        ticker_input = st.text_input(
            "Ticker:", value=st.session_state.get("m5_ticker", "AAPL"),
            placeholder="Ej: AAPL, TSLA, BTC-USD",
            key="m5_ticker_input",
        ).strip().upper()
    with col_p:
        periodo_sel = st.selectbox(
            "Periodo:", options=list(PERIODOS.keys()),
            index=list(PERIODOS.keys()).index(st.session_state.get("m5_periodo", "2y")),
            format_func=lambda k: PERIODOS[k],
            key="m5_periodo_sel",
        )
    with col_c:
        conf_sel = st.selectbox(
            "Confianza principal:",
            options=[0.90, 0.95, 0.99],
            index=1,
            format_func=lambda x: f"{x:.0%}",
            key="m5_conf_sel",
        )
    with col_s:
        n_sims = st.selectbox(
            "Simulaciones MC:",
            options=[10_000, 50_000, 100_000],
            index=1,
            format_func=lambda x: f"{x:,}",
            key="m5_nsims",
        )

    btn = st.button("Calcular VaR / CVaR", type="primary",
                    use_container_width=True, key="m5_btn")

    cache_key = f"m5_{ticker_input}_{periodo_sel}_{conf_sel}_{n_sims}"

    if btn or cache_key not in st.session_state:
        if not ticker_input:
            st.warning("Ingresa un ticker válido.")
            return
        with st.spinner(f"Calculando VaR/CVaR para {ticker_input}..."):
            precios = descargar_close(ticker_input, periodo_sel)
            if precios is None:
                st.error(f"Sin datos para **{ticker_input}**.")
                return
            r  = rendimientos_log(precios)
            vp = var_parametrico(r, conf_sel)
            vh = var_historico(r,   conf_sel)
            vm = var_montecarlo(r,  conf_sel, n_sims=int(n_sims))
            kup= backtesting_kupiec(r, vp["VaR_d"], conf_sel)

        st.session_state[cache_key] = {
            "r": r, "vp": vp, "vh": vh, "vm": vm, "kup": kup,
        }
        st.session_state["m5_ticker"]  = ticker_input
        st.session_state["m5_periodo"] = periodo_sel

    datos = st.session_state.get(cache_key)
    if datos is None:
        st.info("Presiona **Calcular VaR / CVaR** para iniciar.")
        return

    r, vp, vh, vm, kup = (datos["r"], datos["vp"],
                           datos["vh"], datos["vm"], datos["kup"])

    # ── Fórmulas ──────────────────────────────────────────────
    with st.expander("Fórmulas utilizadas", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**VaR Paramétrico**")
            st.latex(r"\text{VaR}_\alpha = \mu + \sigma \cdot z_\alpha")
            st.latex(r"\text{CVaR}_\alpha = \mu - \sigma\,\frac{\phi(z_\alpha)}{1-\alpha}")
        with c2:
            st.markdown("**VaR Histórico**")
            st.latex(r"\text{VaR}_\alpha = -Q_\alpha(r_t)")
            st.latex(r"\text{CVaR}_\alpha = -\mathbb{E}[r_t \mid r_t \leq -\text{VaR}]")
        with c3:
            st.markdown("**Test de Kupiec (LR-uc)**")
            st.latex(r"LR = -2\ln\!\left[\frac{\alpha^x(1-\alpha)^{T-x}}{(x/T)^x(1-x/T)^{T-x}}\right]")

    # ── Métricas clave ────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"#### VaR y CVaR al {conf_sel:.0%} de confianza")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("VaR Param. (d)",  f"{vp['VaR_d']:+.4%}")
    c2.metric("VaR Hist.  (d)",  f"{vh['VaR_d']:+.4%}")
    c3.metric("VaR MC     (d)",  f"{vm['VaR_d']:+.4%}")
    c4.metric("CVaR Param.(d)",  f"{vp['CVaR_d']:+.4%}")
    c5.metric("VaR Param. (a)",  f"{vp['VaR_a']:+.4%}")
    c6.metric("CVaR Param.(a)",  f"{vp['CVaR_a']:+.4%}")

    # ── Tabla comparativa completa ────────────────────────────
    st.markdown("#### Tabla Comparativa — 3 Métodos × 3 Niveles")
    st.info("VaR = pérdida máxima esperada con la confianza indicada  |  CVaR = pérdida media en la cola (Expected Shortfall)")
    df_tabla = tabla_comparativa(r)
    st.dataframe(df_tabla, use_container_width=True, hide_index=True)

    # ── Gráfico comparación de métodos ────────────────────────
    st.plotly_chart(fig_comparacion_metodos(r), use_container_width=True)

    # ── Distribución con líneas VaR/CVaR ─────────────────────
    st.plotly_chart(
        fig_distribucion_var(r, conf_sel, ticker_input),
        use_container_width=True,
    )

    # ── Monte Carlo ───────────────────────────────────────────
    st.plotly_chart(fig_montecarlo(vm, conf_sel), use_container_width=True)

    # ── Backtesting ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Backtesting — Test de Kupiec (LR-uc)")
    st.plotly_chart(
        fig_backtesting(r, vp["VaR_d"], conf_sel, ticker_input),
        use_container_width=True,
    )

    bk1, bk2, bk3, bk4 = st.columns(4)
    bk1.metric("Observaciones",  f"{kup['T']:,}")
    bk2.metric("Violaciones obs.", f"{kup['violaciones']}")
    bk3.metric("Violaciones esp.", f"{kup.get('p_esperadas', 0):.1f}")
    bk4.metric("Kupiec p-value",
               f"{kup['p_value']:.4f}" if not np.isnan(kup.get("p_value", np.nan)) else "N/A",
               delta="Válido ✓" if not kup["rechaza"] else "Inválido ✗",
               delta_color="normal" if not kup["rechaza"] else "inverse")

    if kup.get("advertencia"):
        st.info(kup["advertencia"])
    elif kup["rechaza"]:
        st.error("El VaR subestima el riesgo real — demasiadas violaciones respecto a lo esperado.")
    else:
        st.success("El modelo VaR supera el backtesting. Las violaciones son estadísticamente aceptables.")

    # ── Interpretación automática ─────────────────────────────
    st.markdown("---")
    st.markdown("#### Interpretación Automática")
    msgs = interpretar(r, vp, vh, vm, kup, conf_sel)
    col_a, col_b = st.columns(2)
    for i, m in enumerate(msgs):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")
