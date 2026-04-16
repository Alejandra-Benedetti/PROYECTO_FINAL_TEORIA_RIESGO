# ============================================================
# modules/modulo_8_macro.py
# RiskLab USTA — Módulo 8: Macro y Benchmark
# ============================================================
# Panel macroeconómico: T-Bill, VIX, Oro, Petróleo, FX
# Portafolio igual-ponderado vs S&P 500
# Métricas: Jensen Alpha, Tracking Error, Information Ratio
# Gráficos: Base 100, Drawdown, Beta/Correlación Rolling
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
)

BENCHMARK = "^GSPC"

# ─────────────────────────────────────────────────────────────
# HELPERS DE DATOS
# ─────────────────────────────────────────────────────────────

def _dl_close(ticker: str, period: str = "5d") -> pd.Series:
    """Descarga Close de un ticker; maneja MultiIndex."""
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df.empty:
            return pd.Series(name=ticker, dtype=float)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")
        s = df["Close"].squeeze().dropna()
        s.name = ticker
        return s
    except Exception:
        return pd.Series(name=ticker, dtype=float)


def _log_ret(s: pd.Series) -> pd.Series:
    return np.log(s / s.shift(1)).dropna()


def _portafolio_ew(datos: pd.DataFrame) -> pd.Series:
    """Retorno log de portafolio igual-ponderado (excluye ^GSPC)."""
    cols = [c for c in datos.columns if c != BENCHMARK]
    if not cols:
        cols = list(datos.columns)
    log_r = np.log(datos[cols] / datos[cols].shift(1)).dropna()
    pf = log_r.mean(axis=1)
    pf.name = "Portafolio EW"
    return pf


def _max_dd_series(cum: pd.Series):
    """Calcula serie y valor máximo de drawdown."""
    roll = cum.cummax()
    dd = (cum - roll) / roll
    return dd, float(dd.min())


# ─────────────────────────────────────────────────────────────
# PANEL MACROECONÓMICO
# ─────────────────────────────────────────────────────────────

_MACRO_META = {
    "^IRX":     ("Tasa libre de riesgo", "T-Bill 13-sem (%)",  "%",   True),
    "^TNX":     ("Tasa largo plazo",      "Tesoro 10 años (%)", "%",   True),
    "^VIX":     ("Volatilidad mercado",   "VIX (puntos)",       "pts", False),
    "GC=F":     ("Oro",                   "Spot USD/oz",        "$",   False),
    "CL=F":     ("Petróleo WTI",          "Futuro USD/bbl",     "$",   False),
    "EURUSD=X": ("Tipo de cambio",        "EUR/USD",            "",    False),
    "USDCOP=X": ("Tipo de cambio",        "USD/COP",            "",    False),
}


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_macro():
    """Descarga snapshot de variables macro. Cachea 1h."""
    out = {}
    for tk, (cat, label, unit, is_pct) in _MACRO_META.items():
        try:
            s = _dl_close(tk, period="5d")
            if len(s) > 0:
                val = float(s.iloc[-1])
                chg = float(s.pct_change().iloc[-1]) if len(s) > 1 else 0.0
                out[tk] = {
                    "cat": cat, "label": label, "unit": unit,
                    "is_pct": is_pct, "valor": val, "cambio": chg,
                }
        except Exception:
            pass
    return out


def _fmt_macro_val(d: dict) -> str:
    v = d["valor"]
    if d["unit"] == "%":
        return f"{v:.2f}%"
    elif d["unit"] == "$":
        return f"${v:,.2f}"
    elif d["label"] == "USD/COP":
        return f"{v:,.0f}"
    elif v < 10:
        return f"{v:.4f}"
    else:
        return f"{v:,.2f}"


def _interpretar_macro(macro: dict) -> list:
    msgs = []
    rf = macro.get("^IRX", {}).get("valor")
    vix = macro.get("^VIX", {}).get("valor")
    usdcop = macro.get("USDCOP=X", {}).get("valor")
    tnx = macro.get("^TNX", {}).get("valor")

    if rf is not None:
        if rf > 5:
            msgs.append(f"La tasa libre de riesgo es alta ({rf:.2f}%). Esto reduce el atractivo "
                        "relativo de activos riesgosos y puede presionar las valoraciones equity.")
        elif rf > 3:
            msgs.append(f"La tasa libre de riesgo es moderada ({rf:.2f}%), ofreciendo competencia "
                        "razonable frente a activos de mayor riesgo.")
        else:
            msgs.append(f"La tasa libre de riesgo baja ({rf:.2f}%) favorece la búsqueda de "
                        "rendimiento en renta variable y activos alternativos.")

    if tnx is not None and rf is not None:
        spread = tnx - rf
        msgs.append(f"El diferencial de tasas (10yr − 13w) es {spread:.2f}pp. "
                    + ("Curva normal: expectativas de crecimiento sostenido." if spread > 0.5
                       else "Curva plana/invertida: señal de cautela económica."))

    if vix is not None:
        if vix > 30:
            msgs.append(f"VIX en {vix:.1f} pts — alta incertidumbre de mercado. "
                        "Se recomienda cautela y posiciones defensivas.")
        elif vix > 20:
            msgs.append(f"VIX en {vix:.1f} pts — volatilidad moderada. Mercado en modo alerta.")
        else:
            msgs.append(f"VIX en {vix:.1f} pts — entorno de baja volatilidad y relativa calma.")

    if usdcop is not None:
        msgs.append(f"USD/COP en {usdcop:,.0f}. Para activos denominados en dólares, "
                    "el riesgo cambiario afecta los retornos en pesos colombianos.")
    return msgs


# ─────────────────────────────────────────────────────────────
# CÁLCULO DE MÉTRICAS
# ─────────────────────────────────────────────────────────────

def _calcular_metricas(r_p: pd.Series, r_b: pd.Series, rf_anual: float) -> dict:
    """
    Jensen Alpha, Tracking Error, IR, Sharpe, Sortino, Beta, R², MDD.
    Retornos diarios logarítmicos como input.
    """
    rf_d = rf_anual / 252
    al = pd.concat([r_p, r_b], axis=1).dropna()
    rp = al.iloc[:, 0]
    rb = al.iloc[:, 1]

    beta, alpha_d, r_val, _, _ = stats.linregress(rb.values, rp.values)

    # Jensen Alpha anualizado: α = (α_diario + Rf*(1-β)) * 252
    alpha_j = float((alpha_d + rf_d * (1 - beta)) * 252)

    exc_p = rp - rf_d
    exc_m = rb - rf_d

    sharpe_p = float(exc_p.mean() / exc_p.std() * np.sqrt(252)) if exc_p.std() > 0 else 0.0
    sharpe_b = float(exc_m.mean() / exc_m.std() * np.sqrt(252)) if exc_m.std() > 0 else 0.0

    neg_d = exc_p[exc_p < 0]
    sortino_p = float(exc_p.mean() / neg_d.std() * np.sqrt(252)) if len(neg_d) > 1 else 0.0

    te = float((rp - rb).std() * np.sqrt(252))
    ir = float((rp.mean() - rb.mean()) * 252 / te) if te > 0 else 0.0

    n = len(rp)
    ret_acum_p = float((1 + rp).prod() - 1)
    ret_acum_b = float((1 + rb).prod() - 1)
    ret_anual_p = float((1 + ret_acum_p) ** (252 / n) - 1) if n > 0 else 0.0
    ret_anual_b = float((1 + ret_acum_b) ** (252 / n) - 1) if n > 0 else 0.0
    vol_p = float(rp.std() * np.sqrt(252))
    vol_b = float(rb.std() * np.sqrt(252))

    cum_p = (1 + rp).cumprod()
    cum_b = (1 + rb).cumprod()
    _, mdd_p = _max_dd_series(cum_p)
    _, mdd_b = _max_dd_series(cum_b)

    return {
        "ret_acum_p": ret_acum_p,  "ret_acum_b": ret_acum_b,
        "ret_anual_p": ret_anual_p, "ret_anual_b": ret_anual_b,
        "vol_p": vol_p,             "vol_b": vol_b,
        "sharpe_p": sharpe_p,       "sharpe_b": sharpe_b,
        "sortino_p": sortino_p,
        "beta": float(beta),        "alpha_j": alpha_j,
        "tracking_error": te,       "ir": ir,
        "mdd_p": mdd_p,             "mdd_b": mdd_b,
        "r2": float(r_val ** 2),
        "rf_anual": rf_anual,
        "r_p": rp,                  "r_b": rb,
    }


# ─────────────────────────────────────────────────────────────
# GRÁFICOS
# ─────────────────────────────────────────────────────────────

def _fig_base100(r_p: pd.Series, r_b: pd.Series,
                 name_p: str = "Portafolio EW") -> go.Figure:
    cum_p = (1 + r_p).cumprod() * 100
    cum_b = (1 + r_b).cumprod() * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum_p.index, y=cum_p.values,
                             name=name_p,
                             line=dict(color="#4fc3f7", width=2.5)))
    fig.add_trace(go.Scatter(x=cum_b.index, y=cum_b.values,
                             name="^GSPC (Benchmark)",
                             line=dict(color="#ffd54f", width=2.5, dash="dash")))
    fig.add_hline(y=100, line_dash="dot",
                  line_color="rgba(255,255,255,0.25)", line_width=1)
    fig.update_layout(
        **_DARK,
        title="Rendimiento Acumulado — Base 100",
        yaxis_title="Valor (base 100)",
        height=420,
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def _fig_drawdown(r_p: pd.Series, r_b: pd.Series,
                  name_p: str = "Portafolio EW") -> go.Figure:
    cum_p = (1 + r_p).cumprod()
    cum_b = (1 + r_b).cumprod()
    dd_p, _ = _max_dd_series(cum_p)
    dd_b, _ = _max_dd_series(cum_b)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd_p.index, y=(dd_p * 100).values,
        name=name_p, fill="tozeroy",
        line=dict(color="#ef5350"),
        fillcolor="rgba(239,83,80,0.18)",
    ))
    fig.add_trace(go.Scatter(
        x=dd_b.index, y=(dd_b * 100).values,
        name="^GSPC", fill="tozeroy",
        line=dict(color="#ffd54f", dash="dash"),
        fillcolor="rgba(255,213,79,0.10)",
    ))
    fig.update_layout(
        **_DARK,
        title="Drawdown (%)",
        yaxis_title="Drawdown (%)",
        height=360,
        legend=dict(orientation="h", y=-0.18),
    )
    return fig


def _fig_rolling(r_p: pd.Series, r_b: pd.Series, window: int = 63) -> go.Figure:
    al = pd.concat([r_p, r_b], axis=1).dropna()
    rp = al.iloc[:, 0]
    rb = al.iloc[:, 1]

    cov = rp.rolling(window).cov(rb)
    var = rb.rolling(window).var()
    roll_beta = (cov / var).dropna()
    roll_corr = rp.rolling(window).corr(rb).dropna()

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=[f"Beta Rolling ({window}d)", f"Correlación Rolling ({window}d)"],
        vertical_spacing=0.12,
    )
    fig.add_trace(go.Scatter(x=roll_beta.index, y=roll_beta.values,
                             name="Beta", line=dict(color="#80cbc4", width=2)),
                  row=1, col=1)
    fig.add_hline(y=1, line_dash="dot",
                  line_color="rgba(255,255,255,0.25)", row=1, col=1)
    fig.add_trace(go.Scatter(x=roll_corr.index, y=roll_corr.values,
                             name="Correlación", line=dict(color="#ce93d8", width=2)),
                  row=2, col=1)
    fig.add_hline(y=0, line_dash="dot",
                  line_color="rgba(255,255,255,0.25)", row=2, col=1)
    fig.update_layout(**_DARK, height=520, showlegend=False)
    return fig


def _fig_macro_bars(macro: dict) -> go.Figure:
    labels, vals, colors, texts = [], [], [], []
    for tk, d in macro.items():
        pct = d["cambio"] * 100
        labels.append(d["label"])
        vals.append(pct)
        colors.append("#66bb6a" if pct >= 0 else "#ef5350")
        texts.append(f"{pct:+.2f}%")

    fig = go.Figure(go.Bar(
        x=labels, y=vals,
        marker_color=colors,
        text=texts,
        textposition="outside",
    ))
    fig.update_layout(
        **_DARK,
        title="Variación Diaria — Variables Macroeconómicas (%)",
        yaxis_title="Cambio (%)",
        height=340,
        xaxis_tickangle=-20,
    )
    return fig


# ─────────────────────────────────────────────────────────────
# INTERPRETACIÓN BENCHMARK
# ─────────────────────────────────────────────────────────────

def _interpretar_benchmark(m: dict) -> list:
    msgs = []
    diff = (m["ret_acum_p"] - m["ret_acum_b"]) * 100

    if m["ret_acum_p"] > m["ret_acum_b"]:
        msgs.append(("✅", f"El portafolio **supera** al benchmark en rendimiento acumulado "
                           f"({diff:+.1f}pp)."))
    else:
        msgs.append(("⚠️", f"El portafolio **no logra superar** al benchmark "
                            f"(diferencia: {diff:.1f}pp)."))

    if m["alpha_j"] > 0:
        msgs.append(("✅", f"Alpha de Jensen **positivo** ({m['alpha_j']:+.2%}): el portafolio "
                           "genera valor por encima del retorno esperado por riesgo sistemático."))
    else:
        msgs.append(("⚠️", f"Alpha de Jensen **negativo** ({m['alpha_j']:+.2%}): el portafolio "
                           "no compensa adecuadamente el riesgo asumido."))

    if m["tracking_error"] < 0.05:
        msgs.append(("ℹ️", f"Tracking Error bajo ({m['tracking_error']:.2%}): seguimiento cercano "
                           "al benchmark — comportamiento casi indexado."))
    elif m["tracking_error"] < 0.15:
        msgs.append(("ℹ️", f"Tracking Error moderado ({m['tracking_error']:.2%}): desviación "
                           "controlada respecto al benchmark."))
    else:
        msgs.append(("⚠️", f"Tracking Error elevado ({m['tracking_error']:.2%}): el portafolio "
                           "se desvía significativamente del benchmark."))

    if m["ir"] > 0.5:
        msgs.append(("✅", f"Information Ratio sólido ({m['ir']:.2f}): excelente retorno "
                           "por unidad de riesgo activo."))
    elif m["ir"] > 0:
        msgs.append(("✅", f"Information Ratio positivo ({m['ir']:.2f}): desempeño relativo "
                           "favorable frente al benchmark."))
    else:
        msgs.append(("⚠️", f"Information Ratio negativo ({m['ir']:.2f}): revisar "
                           "composición del portafolio."))

    beta_txt = (
        f"Beta = {m['beta']:.2f} — portafolio **agresivo**, amplifica movimientos del mercado."
        if m["beta"] > 1.2 else
        f"Beta = {m['beta']:.2f} — portafolio **defensivo**, menor sensibilidad al mercado."
        if m["beta"] < 0.8 else
        f"Beta = {m['beta']:.2f} — sensibilidad al mercado cercana a 1 (neutral)."
    )
    msgs.append(("ℹ️", beta_txt))

    return msgs


# ─────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL STREAMLIT
# ─────────────────────────────────────────────────────────────

def contenido_macro():
    """Módulo 8 — Macro y Benchmark."""
    if st.session_state.get("datos") is None:
        st.warning("Primero carga datos en el módulo DATOS.")
        return

    datos: pd.DataFrame = st.session_state.datos
    periodo = st.session_state.get("periodo_activo", "2y")

    # ═══════════════════════════════════════════════════════
    # 1. PANEL MACROECONÓMICO
    # ═══════════════════════════════════════════════════════
    st.markdown("### Panel Macroeconómico")

    with st.spinner("Obteniendo variables macroeconómicas…"):
        macro = _fetch_macro()

    if macro:
        # Cards
        n_cols = min(len(macro), 7)
        cols_m = st.columns(n_cols)
        for idx, (tk, d) in enumerate(macro.items()):
            chg_pct = d["cambio"] * 100
            cols_m[idx % n_cols].metric(
                label=d["label"],
                value=_fmt_macro_val(d),
                delta=f"{chg_pct:+.2f}% hoy",
            )

        st.plotly_chart(_fig_macro_bars(macro), use_container_width=True)

        interp_m = _interpretar_macro(macro)
        if interp_m:
            with st.expander("Interpretación Macroeconómica", expanded=True):
                for msg in interp_m:
                    st.markdown(f"- {msg}")
    else:
        st.warning("No se pudieron obtener variables macro. Verifica la conexión.")

    st.markdown("---")

    # ═══════════════════════════════════════════════════════
    # 2. CONFIGURACIÓN DEL PORTAFOLIO
    # ═══════════════════════════════════════════════════════
    st.markdown("### Comparación Portafolio vs Benchmark (^GSPC)")

    activos_disp = [c for c in datos.columns if c != BENCHMARK]
    if not activos_disp:
        st.error("No hay activos disponibles (solo benchmark).")
        return

    # Preservar selección previa; descartar opciones que ya no existen
    _m8key = "m8_sel_activos"
    if _m8key in st.session_state:
        _prev = [x for x in st.session_state[_m8key] if x in activos_disp]
        if _prev:
            st.session_state[_m8key] = _prev

    sel_activos = st.multiselect(
        "Activos del portafolio (igual ponderado):",
        options=activos_disp,
        default=activos_disp,
        key=_m8key,
    )
    if not sel_activos:
        st.info("Selecciona al menos un activo para construir el portafolio.")
        return

    # Tasa libre de riesgo
    rf_anual = 0.0525  # fallback
    if "^IRX" in macro:
        rf_anual = macro["^IRX"]["valor"] / 100

    # Returns portafolio
    r_p = _portafolio_ew(datos[sel_activos])

    # Returns benchmark
    if BENCHMARK in datos.columns:
        r_b = _log_ret(datos[BENCHMARK])
    else:
        with st.spinner("Descargando ^GSPC…"):
            s_b = _dl_close(BENCHMARK, period=periodo)
        if s_b.empty:
            st.error("No se pudo descargar el benchmark ^GSPC.")
            return
        r_b = _log_ret(s_b)
    r_b.name = "^GSPC"

    # Alinear
    al = pd.concat([r_p, r_b], axis=1).dropna()
    if len(al) < 60:
        st.error("Historial insuficiente para el análisis benchmark (< 60 días).")
        return
    r_p_al = al.iloc[:, 0]
    r_b_al = al.iloc[:, 1]

    # ═══════════════════════════════════════════════════════
    # 3. MÉTRICAS
    # ═══════════════════════════════════════════════════════
    with st.spinner("Calculando métricas…"):
        m = _calcular_metricas(r_p_al, r_b_al, rf_anual)

    # KPIs rápidos
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Alpha Jensen",      f"{m['alpha_j']:+.2%}",
              delta="Positivo" if m["alpha_j"] > 0 else "Negativo")
    k2.metric("Tracking Error",    f"{m['tracking_error']:.2%}")
    k3.metric("Information Ratio", f"{m['ir']:.2f}",
              delta="IR > 0" if m["ir"] > 0 else "IR < 0")
    k4.metric("Beta Sistemático",  f"{m['beta']:.3f}")

    st.markdown("---")

    # ═══════════════════════════════════════════════════════
    # 4. GRÁFICOS
    # ═══════════════════════════════════════════════════════
    st.plotly_chart(_fig_base100(r_p_al, r_b_al), use_container_width=True)

    # ── Tabla comparativa ─────────────────────────────────
    st.markdown("#### Tabla de Desempeño Comparativa")
    tabla = pd.DataFrame({
        "Métrica": [
            "Retorno Acumulado",
            "Retorno Anualizado",
            "Volatilidad Anualizada",
            "Ratio de Sharpe",
            "Ratio de Sortino",
            "Max Drawdown",
        ],
        "Portafolio EW": [
            f"{m['ret_acum_p']:+.2%}",
            f"{m['ret_anual_p']:+.2%}",
            f"{m['vol_p']:.2%}",
            f"{m['sharpe_p']:.3f}",
            f"{m['sortino_p']:.3f}",
            f"{m['mdd_p']:.2%}",
        ],
        "Benchmark ^GSPC": [
            f"{m['ret_acum_b']:+.2%}",
            f"{m['ret_anual_b']:+.2%}",
            f"{m['vol_b']:.2%}",
            f"{m['sharpe_b']:.3f}",
            "—",
            f"{m['mdd_b']:.2%}",
        ],
    })
    st.dataframe(tabla, use_container_width=True, hide_index=True)

    # ── Métricas diferenciales ────────────────────────────
    st.markdown("#### Métricas Diferenciales")
    d1, d2, d3 = st.columns(3)
    d1.metric("Alpha de Jensen",    f"{m['alpha_j']:+.2%}",
              help=r"α = Rp − [Rf + β·(Rm − Rf)]")
    d2.metric("Tracking Error",     f"{m['tracking_error']:.2%}",
              help="TE = σ(Rp − Rm) × √252")
    d3.metric("Information Ratio",  f"{m['ir']:.3f}",
              help="IR = (Rp − Rm)·252 / TE")

    d4, d5, d6 = st.columns(3)
    d4.metric("R² vs Benchmark",         f"{m['r2']:.3f}",
              help="Varianza del portafolio explicada por el benchmark")
    d5.metric("Beta Sistemático",        f"{m['beta']:.3f}",
              help="β = Cov(Rp, Rm) / Var(Rm)")
    d6.metric("Sortino (portafolio)",    f"{m['sortino_p']:.3f}",
              help="Sharpe usando solo volatilidad de retornos negativos")

    st.markdown("---")
    st.plotly_chart(_fig_drawdown(r_p_al, r_b_al), use_container_width=True)

    with st.expander("Beta y Correlación Rolling (63 días)", expanded=False):
        st.plotly_chart(_fig_rolling(r_p_al, r_b_al), use_container_width=True)

    # ═══════════════════════════════════════════════════════
    # 5. INTERPRETACIÓN
    # ═══════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("#### Interpretación Financiera")
    interp = _interpretar_benchmark(m)
    col_i1, col_i2 = st.columns(2)
    for i, (ico, msg) in enumerate(interp):
        (col_i1 if i % 2 == 0 else col_i2).markdown(f"{ico} {msg}")

    # ═══════════════════════════════════════════════════════
    # 6. DESCARGA
    # ═══════════════════════════════════════════════════════
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    _fig_b100 = _fig_base100(r_p_al, r_b_al)
    _fig_dd   = _fig_drawdown(r_p_al, r_b_al)

    _metricas_dl = [
        {"label": "Alpha de Jensen",      "valor": f"{m['alpha_j']:+.2%}",
         "delta_tipo": "pos" if m["alpha_j"] > 0 else "neg"},
        {"label": "Tracking Error",       "valor": f"{m['tracking_error']:.2%}"},
        {"label": "Information Ratio",    "valor": f"{m['ir']:.2f}"},
        {"label": "Beta sistemático",     "valor": f"{m['beta']:.3f}"},
        {"label": "Retorno anual portaf.","valor": f"{m['ret_anual_p']:+.2%}"},
        {"label": "Retorno anual benchm.","valor": f"{m['ret_anual_b']:+.2%}"},
        {"label": "Sharpe portafolio",    "valor": f"{m['sharpe_p']:.3f}"},
        {"label": "Max Drawdown portaf.", "valor": f"{m['mdd_p']:.2%}"},
    ]
    _interps_dl = [
        {"titulo": ico + " " + msg.replace("**", ""), "detalle": "", "tipo": "success" if "✅" in ico else "info"}
        for ico, msg in interp
    ]

    # Macro snapshot table
    _df_macro = pd.DataFrame([
        {"Variable": d["label"], "Valor": _fmt_macro_val(d),
         "Cambio hoy": f"{d['cambio']*100:+.2f}%"}
        for d in macro.values()
    ]) if macro else pd.DataFrame()

    # Per-ticker: reporte individual para cada activo del portafolio
    _per_ticker_m8 = {}
    for tk in sel_activos:
        if tk not in datos.columns:
            continue
        r_tk = _log_ret(datos[tk])
        al_tk = pd.concat([r_tk, r_b_al], axis=1).dropna()
        if len(al_tk) < 30:
            continue
        r_tk_al = al_tk.iloc[:, 0]
        r_b_tk  = al_tk.iloc[:, 1]
        cum_tk  = (1 + r_tk_al).cumprod() * 100
        cum_b   = (1 + r_b_tk).cumprod() * 100
        _fig_tk_b100 = go.Figure()
        _fig_tk_b100.add_trace(go.Scatter(x=cum_tk.index, y=cum_tk.values,
                                          name=tk, line=dict(color="#4fc3f7", width=2.5)))
        _fig_tk_b100.add_trace(go.Scatter(x=cum_b.index, y=cum_b.values,
                                          name="S&P 500", line=dict(color="#ffd54f", width=2, dash="dash")))
        _fig_tk_b100.add_hline(y=100, line_dash="dot", line_color="rgba(255,255,255,0.25)")
        _fig_tk_b100.update_layout(**_DARK, title=f"{tk} vs S&P 500 — Base 100", height=380)

        m_tk = _calcular_metricas(r_tk_al, r_b_tk, rf_anual)
        _met_tk = [
            {"label": "Retorno anual",   "valor": f"{m_tk['ret_anual_p']:+.2%}"},
            {"label": "Riesgo anual",    "valor": f"{m_tk['vol_p']:.2%}"},
            {"label": "Sharpe",          "valor": f"{m_tk['sharpe_p']:.3f}"},
            {"label": "Beta vs S&P500",  "valor": f"{m_tk['beta']:.3f}"},
            {"label": "Alpha Jensen",    "valor": f"{m_tk['alpha_j']:+.2%}"},
            {"label": "Max Drawdown",    "valor": f"{m_tk['mdd_p']:.2%}"},
        ]
        _html_tk = generar_html(
            modulo=f"Módulo 8 — Macro | {tk}",
            ticker=tk,
            periodo=periodo,
            metricas=_met_tk,
            secciones=[{"titulo": f"{tk} vs S&P 500 (Base 100)",
                         "caption": "Evolución del precio desde el inicio del periodo.",
                         "fig": _fig_tk_b100}],
            interpretaciones=[],
            tablas=[{"titulo": "Variables macroeconómicas", "df": _df_macro}] if not _df_macro.empty else [],
        )
        _excel_tk = generar_excel(
            modulo=f"Módulo 8 — Macro | {tk}",
            ticker=tk,
            metricas=_met_tk,
            tablas=[{"titulo": "Macro snapshot", "df": _df_macro}] if not _df_macro.empty else [],
            interpretaciones=[],
        )
        _per_ticker_m8[tk] = {"html": _html_tk, "excel": _excel_tk}

    html_report = generar_html(
        modulo="Módulo 8 — Macro y Benchmark",
        ticker=", ".join(sel_activos),
        periodo=periodo,
        metricas=_metricas_dl,
        secciones=[
            {"titulo": "Rendimiento Acumulado vs S&P 500 (Base 100)",
             "caption": "Portafolio igual-ponderado vs benchmark.",
             "fig": _fig_b100},
            {"titulo": "Drawdown (%)",
             "caption": "Caída máxima desde el pico acumulado.",
             "fig": _fig_dd},
        ],
        interpretaciones=_interps_dl,
        tablas=[
            {"titulo": "Comparativa Portafolio vs Benchmark", "df": tabla},
            {"titulo": "Variables macroeconómicas", "df": _df_macro},
        ],
    )
    excel_bytes = generar_excel(
        modulo="Módulo 8 — Macro y Benchmark",
        ticker=", ".join(sel_activos),
        metricas=_metricas_dl,
        tablas=[
            {"titulo": "Desempeno portafolio", "df": tabla},
            {"titulo": "Macro snapshot",       "df": _df_macro},
        ],
        interpretaciones=_interps_dl,
    )
    seccion_descarga(
        html_report, excel_bytes,
        "_".join(sel_activos[:4]), "M8_Macro",
        per_ticker=_per_ticker_m8 if _per_ticker_m8 else None,
    )

    # ═══════════════════════════════════════════════════════
    # 7. FÓRMULAS
    # ═══════════════════════════════════════════════════════
    with st.expander("Fórmulas y Metodología", expanded=False):
        st.markdown(r"""
**Alpha de Jensen** (exceso de retorno sobre lo esperado por CAPM)
$$\alpha_J = R_p - \left[R_f + \beta \cdot (R_m - R_f)\right]$$

**Tracking Error** (riesgo activo anualizado)
$$TE = \sigma(R_p - R_m) \times \sqrt{252}$$

**Information Ratio** (retorno activo por unidad de riesgo activo)
$$IR = \frac{(R_p - R_m) \times 252}{TE}$$

**Beta Sistemático**
$$\beta = \frac{\text{Cov}(R_p,\, R_m)}{\text{Var}(R_m)}$$

**Max Drawdown**
$$MDD = \min_t \left(\frac{P_t - \max_{s \leq t} P_s}{\max_{s \leq t} P_s}\right)$$

**Portafolio Igual Ponderado**
$$R_{EW,t} = \frac{1}{N} \sum_{i=1}^{N} R_{i,t}$$
""")
