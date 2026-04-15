# =============================================================
# modules/modulo_6_markowitz.py
# RiskLab USTA — Módulo 6: Optimización de Portafolios (Markowitz)
# =============================================================
# Simulación Monte Carlo: 10,000+ portafolios
# Frontera eficiente, MVP y Max Sharpe
# Heatmap de correlaciones
# Portafolio por rendimiento objetivo
# =============================================================

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.optimize import minimize

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────

PERIODOS = {"1y": "1 año", "2y": "2 años", "5y": "5 años"}
RF_DEFAULT = 0.045   # fallback tasa libre de riesgo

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

def descargar_multi(tickers: list[str], periodo: str) -> pd.DataFrame | None:
    """
    Descarga precios de cierre para múltiples tickers.

    Returns:
        DataFrame con un ticker por columna, o None si falla.
    """
    try:
        df = yf.download(
            tickers, period=periodo,
            auto_adjust=True, progress=False,
            group_by="column",
        )
        if df is None or df.empty:
            return None

        # Extraer Close según estructura de columnas
        if isinstance(df.columns, pd.MultiIndex):
            close = df["Close"]
        else:
            close = df[["Close"]] if "Close" in df.columns else df

        close = close.dropna(axis=1, how="all").ffill().bfill()
        close = close.dropna()
        if len(close) < 30 or len(close.columns) < 2:
            return None
        return close
    except Exception as e:
        st.error(f"Error descargando datos: {e}")
        return None


def rendimientos_log(precios: pd.DataFrame) -> pd.DataFrame:
    """r_t = ln(P_t / P_{t-1}) — retorna DataFrame con mismas columnas."""
    return np.log(precios / precios.shift(1)).dropna()


def obtener_rf() -> float:
    """Tasa libre de riesgo actual (^IRX)."""
    try:
        tick = yf.Ticker("^IRX")
        hist = tick.history(period="5d")
        if hist.empty:
            return RF_DEFAULT
        return float(hist["Close"].dropna().iloc[-1]) / 100
    except Exception:
        return RF_DEFAULT


# ─────────────────────────────────────────────────────────────
# 2. MÉTRICAS DE PORTAFOLIO
# ─────────────────────────────────────────────────────────────

def metricas_portafolio(pesos: np.ndarray, media: np.ndarray,
                         cov: np.ndarray, rf: float) -> tuple:
    """
    Calcula retorno, volatilidad y Sharpe de un portafolio.

    Fórmulas:
      E(Rp) = Σ w_i · E(R_i)           (retorno anualizado)
      σ²p   = w^T · Σ · w               (varianza)
      Sharpe = (E(Rp) - Rf) / σp

    Returns:
        (retorno_anual, vol_anual, sharpe)
    """
    ret = float(np.dot(pesos, media) * 252)
    vol = float(np.sqrt(np.dot(pesos.T, np.dot(cov * 252, pesos))))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


# ─────────────────────────────────────────────────────────────
# 3. SIMULACIÓN MONTE CARLO
# ─────────────────────────────────────────────────────────────

def simular_portafolios(rendimientos: pd.DataFrame, rf: float,
                         n_sims: int = 10_000) -> dict:
    """
    Genera n_sims portafolios aleatorios y calcula sus métricas.

    Cada portafolio: pesos aleatorios que suman 1, sin posiciones cortas.

    Returns:
        dict con arrays: retornos, volatilidades, sharpes, pesos
    """
    n       = len(rendimientos.columns)
    media   = rendimientos.mean().values
    cov     = rendimientos.cov().values
    rng     = np.random.default_rng(seed=42)

    rets, vols, sharpes = np.zeros(n_sims), np.zeros(n_sims), np.zeros(n_sims)
    pesos_todos = np.zeros((n_sims, n))

    for i in range(n_sims):
        w = rng.random(n)
        w /= w.sum()
        r, v, s = metricas_portafolio(w, media, cov, rf)
        rets[i], vols[i], sharpes[i] = r, v, s
        pesos_todos[i] = w

    return {
        "retornos":   rets,
        "vols":       vols,
        "sharpes":    sharpes,
        "pesos":      pesos_todos,
        "tickers":    list(rendimientos.columns),
        "media":      media,
        "cov":        cov,
        "rf":         rf,
    }


# ─────────────────────────────────────────────────────────────
# 4. PORTAFOLIOS ÓPTIMOS (SCIPY)
# ─────────────────────────────────────────────────────────────

def _neg_sharpe(w, media, cov, rf):
    r, v, s = metricas_portafolio(w, media, cov, rf)
    return -s

def _volatilidad(w, media, cov, rf):
    _, v, _ = metricas_portafolio(w, media, cov, rf)
    return v

def _neg_retorno(w, media, cov, rf):
    r, _, _ = metricas_portafolio(w, media, cov, rf)
    return -r


def optimizar(sim: dict) -> dict:
    """
    Optimiza dos portafolios usando scipy.minimize:
      - MVP  : mínima varianza
      - MaxSR: máximo Sharpe

    Constraints: Σw_i = 1, w_i ≥ 0 (sin ventas en corto)
    """
    n     = len(sim["tickers"])
    media = sim["media"]
    cov   = sim["cov"]
    rf    = sim["rf"]

    w0          = np.ones(n) / n
    bounds      = [(0, 1)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

    # Mínima varianza
    res_mvp = minimize(
        _volatilidad, w0,
        args=(media, cov, rf),
        method="SLSQP", bounds=bounds, constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w_mvp = res_mvp.x / res_mvp.x.sum()
    r_mvp, v_mvp, s_mvp = metricas_portafolio(w_mvp, media, cov, rf)

    # Máximo Sharpe
    res_ms = minimize(
        _neg_sharpe, w0,
        args=(media, cov, rf),
        method="SLSQP", bounds=bounds, constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w_ms = res_ms.x / res_ms.x.sum()
    r_ms, v_ms, s_ms = metricas_portafolio(w_ms, media, cov, rf)

    return {
        "mvp":    {"pesos": w_mvp, "retorno": r_mvp, "vol": v_mvp, "sharpe": s_mvp},
        "maxsr":  {"pesos": w_ms,  "retorno": r_ms,  "vol": v_ms,  "sharpe": s_ms},
    }


def portafolio_objetivo(sim: dict, ret_objetivo: float) -> dict | None:
    """
    Portafolio de mínima varianza para un retorno objetivo dado.
    Resuelve: min σ²  sujeto a  E(Rp)=ret_obj, Σw=1, w≥0
    """
    n     = len(sim["tickers"])
    media = sim["media"]
    cov   = sim["cov"]
    rf    = sim["rf"]

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1},
        {"type": "eq", "fun": lambda w: metricas_portafolio(w, media, cov, rf)[0] - ret_objetivo},
    ]
    res = minimize(
        _volatilidad, np.ones(n)/n,
        args=(media, cov, rf),
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not res.success:
        return None
    w = res.x / res.x.sum()
    r, v, s = metricas_portafolio(w, media, cov, rf)
    return {"pesos": w, "retorno": r, "vol": v, "sharpe": s}


# ─────────────────────────────────────────────────────────────
# 5. GRÁFICOS
# ─────────────────────────────────────────────────────────────

def fig_heatmap(rendimientos: pd.DataFrame) -> go.Figure:
    """Heatmap interactivo de correlaciones."""
    corr = rendimientos.corr()
    tks  = corr.columns.tolist()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=tks, y=tks,
        colorscale="RdBu_r",
        zmid=0, zmin=-1, zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in corr.values],
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorbar=dict(title="Correlación"),
    ))
    fig.update_layout(
        title="Matriz de Correlaciones",
        height=max(350, len(tks) * 55),
        **_DARK,
    )
    return fig


def fig_frontera(sim: dict, opt: dict) -> go.Figure:
    """Nube de portafolios + puntos óptimos coloreados por Sharpe."""
    fig = go.Figure()

    # Nube Monte Carlo
    fig.add_trace(go.Scatter(
        x=sim["vols"] * 100,
        y=sim["retornos"] * 100,
        mode="markers",
        marker=dict(
            color=sim["sharpes"],
            colorscale="Viridis",
            size=3, opacity=0.6,
            colorbar=dict(title="Sharpe", thickness=12),
        ),
        name=f"Portafolios ({len(sim['vols']):,})",
        hovertemplate="Vol: %{x:.2f}%<br>Ret: %{y:.2f}%<extra></extra>",
    ))

    # MVP
    mvp = opt["mvp"]
    fig.add_trace(go.Scatter(
        x=[mvp["vol"] * 100], y=[mvp["retorno"] * 100],
        mode="markers+text",
        marker=dict(color="#2196F3", size=16, symbol="star"),
        name=f"Mín. Varianza  (S={mvp['sharpe']:.3f})",
        text=["MVP"], textposition="top right",
        textfont=dict(size=12, color="#2196F3"),
    ))

    # Max Sharpe
    ms = opt["maxsr"]
    fig.add_trace(go.Scatter(
        x=[ms["vol"] * 100], y=[ms["retorno"] * 100],
        mode="markers+text",
        marker=dict(color="#EF5350", size=16, symbol="star"),
        name=f"Máx. Sharpe  (S={ms['sharpe']:.3f})",
        text=["MaxSR"], textposition="top right",
        textfont=dict(size=12, color="#EF5350"),
    ))

    fig.update_layout(
        title="Frontera Eficiente — Markowitz",
        xaxis_title="Volatilidad Anual (%)",
        yaxis_title="Retorno Esperado Anual (%)",
        height=520,
        legend=dict(orientation="h", y=1.02),
        **_DARK,
    )
    return fig


def fig_pesos(pesos: np.ndarray, tickers: list[str], titulo: str) -> go.Figure:
    """Gráfico de barras claro de pesos. Pregunta: ¿En qué estoy invirtiendo?"""
    colores_base = ["#2196F3", "#26a69a", "#FF9800", "#E91E63",
                    "#9C27B0", "#00BCD4", "#FFEB3B", "#4CAF50"]
    tks    = []
    ws     = []
    colors = []
    for i, (tk, w) in enumerate(zip(tickers, pesos)):
        tks.append(tk)
        ws.append(w * 100)
        colors.append(colores_base[i % len(colores_base)])

    fig = go.Figure(go.Bar(
        x=tks,
        y=ws,
        marker_color=colors,
        opacity=0.88,
        text=[f"{w:.1f}%" for w in ws],
        textposition="outside",
        textfont=dict(size=14, color="#e0e0e0"),
    ))
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15)),
        xaxis_title="Activo",
        yaxis_title="Porcentaje del portafolio (%)",
        yaxis=dict(range=[0, max(ws) * 1.2]),
        showlegend=False,
        height=360,
        **_DARK,
    )
    return fig


def fig_composicion(opt: dict, tickers: list[str]) -> go.Figure:
    """Barras de composición para MVP y MaxSR lado a lado."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Mínima Varianza (MVP)", "Máximo Sharpe (MaxSR)"],
    )
    colores = px.colors.qualitative.Pastel

    for col, key in [(1, "mvp"), (2, "maxsr")]:
        pesos = opt[key]["pesos"]
        for i, (tk, w) in enumerate(zip(tickers, pesos)):
            if w > 0.001:
                fig.add_trace(go.Bar(
                    x=[tk], y=[w * 100],
                    name=tk, showlegend=(col == 1),
                    marker_color=colores[i % len(colores)],
                    text=[f"{w:.1%}"], textposition="outside",
                ), row=1, col=col)

    fig.update_layout(
        title="Composición de Portafolios Óptimos",
        yaxis_title="Peso (%)", barmode="group",
        height=380, **_DARK,
    )
    return fig


def fig_torta(pesos: np.ndarray, tickers: list[str],
               titulo: str) -> go.Figure:
    """Gráfico de torta de la composición del portafolio."""
    filtro = [(tk, w) for tk, w in zip(tickers, pesos) if w > 0.001]
    tks, ws = zip(*filtro) if filtro else ([], [])
    fig = go.Figure(go.Pie(
        labels=tks, values=[w * 100 for w in ws],
        hole=0.45,
        texttemplate="%{label}<br>%{value:.1f}%",
        marker=dict(colors=px.colors.qualitative.Pastel),
    ))
    fig.update_layout(title=titulo, height=320, **_DARK)
    return fig


# ─────────────────────────────────────────────────────────────
# 6. INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

def interpretar(sim: dict, opt: dict,
                rendimientos: pd.DataFrame) -> list[dict]:
    """Señales interpretativas en lenguaje humano sobre el portafolio."""
    msgs = []
    mvp  = opt["mvp"]
    ms   = opt["maxsr"]
    corr = rendimientos.corr()
    n    = len(sim["tickers"])

    # ¿Qué tan bien distribuido está?
    triu = corr.values[np.triu_indices(n, k=1)]
    corr_media = float(triu.mean())
    if corr_media < 0.3:
        msgs.append({
            "titulo": "🟢 Los activos se complementan bien entre sí",
            "detalle": ("Cuando uno baja, los otros no necesariamente bajan también. "
                        "Eso reduce el riesgo total del portafolio."),
            "tipo": "success",
        })
    elif corr_media < 0.6:
        msgs.append({
            "titulo": "🟡 Los activos están relacionados moderadamente",
            "detalle": "Hay algo de diversificación, pero los activos tienden a moverse en la misma dirección.",
            "tipo": "info",
        })
    else:
        msgs.append({
            "titulo": "🔴 Los activos se mueven muy juntos",
            "detalle": ("Cuando uno cae, los demás también suelen caer. "
                        "Poca protección real por diversificación."),
            "tipo": "error",
        })

    # Cuánto riesgo ahorro combinando activos
    vols_ind  = (rendimientos.std() * np.sqrt(252)).values
    vol_prom  = float(vols_ind.mean())
    reduccion = (vol_prom - mvp["vol"]) / vol_prom
    if reduccion > 0.05:
        msgs.append({
            "titulo": f"🟢 Combinando activos reduces el riesgo un {reduccion:.0%}",
            "detalle": (f"Cada activo por separado tiene en promedio un riesgo de {vol_prom:.1%}. "
                        f"El portafolio óptimo lo reduce a {mvp['vol']:.1%}."),
            "tipo": "success",
        })

    # Mejor opción: más retorno por el mismo riesgo
    msgs.append({
        "titulo": f"⭐ El mejor portafolio da {ms['retorno']:+.1%}/año con riesgo de {ms['vol']:.1%}",
        "detalle": ("Esta combinación es la que da el mayor retorno por cada unidad de riesgo asumido. "
                    "Es el portafolio recomendado para maximizar ganancias ajustadas por riesgo."),
        "tipo": "success",
    })

    # Opción conservadora: mínimo riesgo
    msgs.append({
        "titulo": f"🔵 El portafolio más conservador tiene un riesgo de {mvp['vol']:.1%}",
        "detalle": (f"Retorno esperado de {mvp['retorno']:+.1%}/año. "
                    "Para inversores que prefieren la estabilidad sobre el retorno."),
        "tipo": "info",
    })

    # Concentración
    tk_dom = sim["tickers"][np.argmax(ms["pesos"])]
    w_dom  = float(np.max(ms["pesos"]))
    if w_dom > 0.5:
        msgs.append({
            "titulo": f"⚠️ El portafolio óptimo pone más del {w_dom:.0%} en {tk_dom}",
            "detalle": ("Mucha concentración en un solo activo. Si ese activo cae fuerte, "
                        "el portafolio entero se ve afectado. Considera diversificar más."),
            "tipo": "warning",
        })

    return msgs


# ─────────────────────────────────────────────────────────────
# 7. FUNCIÓN STREAMLIT
# ─────────────────────────────────────────────────────────────

def contenido_markowitz():
    """Módulo 6 completo renderizado dentro del modal de RiskLab."""

    # ── Controles ─────────────────────────────────────────────
    col_t, col_p, col_s = st.columns([3, 1, 1])
    with col_t:
        raw = st.text_input(
            "Tickers del portafolio (mín. 2):",
            value=st.session_state.get("m6_tickers",
                                       "AAPL, MSFT, TSLA, NVDA, META"),
            placeholder="Ej: AAPL, MSFT, TSLA, BTC-USD",
            key="m6_tickers_input",
        )
    with col_p:
        periodo_sel = st.selectbox(
            "Periodo:",
            options=list(PERIODOS.keys()),
            index=list(PERIODOS.keys()).index(
                st.session_state.get("m6_periodo", "2y")
            ),
            format_func=lambda k: PERIODOS[k],
            key="m6_periodo_sel",
        )
    with col_s:
        n_sims = st.selectbox(
            "Simulaciones:",
            options=[5_000, 10_000, 20_000],
            index=1,
            format_func=lambda x: f"{x:,}",
            key="m6_nsims",
        )

    tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    if len(tickers) < 2:
        st.warning("Ingresa al menos 2 tickers.")
        return

    btn = st.button("Optimizar Portafolio", type="primary",
                    use_container_width=True, key="m6_btn")

    cache_key = f"m6_{'-'.join(sorted(tickers))}_{periodo_sel}_{n_sims}"

    if btn or cache_key not in st.session_state:
        with st.spinner(f"Descargando {len(tickers)} activos y simulando {n_sims:,} portafolios..."):
            precios = descargar_multi(tickers, periodo_sel)
            if precios is None or len(precios.columns) < 2:
                st.error("No se pudieron descargar datos suficientes. Verifica los tickers.")
                return

            tickers_ok = list(precios.columns)
            rend       = rendimientos_log(precios)
            rf         = obtener_rf()
            sim        = simular_portafolios(rend, rf, n_sims=int(n_sims))
            opt        = optimizar(sim)

        st.session_state[cache_key] = {
            "precios": precios, "rend": rend,
            "sim": sim, "opt": opt, "tickers_ok": tickers_ok,
        }
        st.session_state["m6_tickers"]  = raw
        st.session_state["m6_periodo"]  = periodo_sel

    datos = st.session_state.get(cache_key)
    if datos is None:
        st.info("Presiona **Optimizar Portafolio** para iniciar.")
        return

    rend       = datos["rend"]
    sim        = datos["sim"]
    opt        = datos["opt"]
    tickers_ok = datos["tickers_ok"]
    rf         = sim["rf"]

    mvp = opt["mvp"]
    ms  = opt["maxsr"]

    # ── Métricas simples ──────────────────────────────────────
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mejor portafolio — Retorno/año",  f"{ms['retorno']:+.1%}")
    c2.metric("Mejor portafolio — Riesgo/año",   f"{ms['vol']:.1%}")
    c3.metric("Portafolio conservador — Retorno",f"{mvp['retorno']:+.1%}")
    c4.metric("Portafolio conservador — Riesgo", f"{mvp['vol']:.1%}")

    st.markdown("---")

    # ── Generar figuras ───────────────────────────────────────
    _fig_pesos_ms  = fig_pesos(ms["pesos"], tickers_ok,
                               "Distribución del portafolio recomendado (Máximo Sharpe)")
    _fig_pesos_mvp = fig_pesos(mvp["pesos"], tickers_ok,
                               "Distribución del portafolio conservador (Mínima Varianza)")
    _fig_frontera  = fig_frontera(sim, opt)
    msgs           = interpretar(sim, opt, rend)

    # ── Gráfico 1 (NUEVO): ¿En qué estoy invirtiendo? ────────
    st.markdown("##### ¿En qué estoy invirtiendo? (Portafolio recomendado)")
    st.caption("Este es el portafolio con mejor relación entre ganancia y riesgo. "
               "Cada barra muestra qué porcentaje va a cada activo.")
    st.plotly_chart(_fig_pesos_ms, use_container_width=True)

    # Comparación con el conservador
    st.caption("Comparación: portafolio conservador (mínimo riesgo)")
    st.plotly_chart(_fig_pesos_mvp, use_container_width=True)

    # ── Gráfico 2: Frontera eficiente ─────────────────────────
    st.markdown("##### ¿Cómo se comparan todos los portafolios posibles?")
    st.caption("Cada punto es un portafolio. Los puntos más arriba a la izquierda son los mejores "
               "(más retorno, menos riesgo). Las estrellas son los portafolios óptimos.")
    st.plotly_chart(_fig_frontera, use_container_width=True)

    # ── Correlaciones (expander) ──────────────────────────────
    with st.expander("Ver: ¿Cómo se relacionan los activos entre sí?", expanded=False):
        corr = rend.corr()
        triu = corr.values[np.triu_indices(len(tickers_ok), k=1)]
        st.caption(f"Relación promedio entre activos: {triu.mean():.2f}  "
                   f"(0 = independientes, 1 = se mueven igual, -1 = opuestos)")
        st.plotly_chart(fig_heatmap(rend), use_container_width=True)

    # ── Portafolio por objetivo (expander) ────────────────────
    with st.expander("Calcular portafolio para un retorno específico", expanded=False):
        r_min = float(np.percentile(rend.mean() * 252, 20))
        r_max = float(np.percentile(rend.mean() * 252, 80))
        ret_obj = st.slider(
            "Retorno anual que quiero lograr:",
            min_value=round(r_min, 3), max_value=round(r_max, 3),
            value=round((r_min + r_max) / 2, 3),
            step=0.005, format="%.1f%%", key="m6_ret_obj",
        )
        if st.button("Calcular", key="m6_btn_obj"):
            with st.spinner("Calculando..."):
                res_obj = portafolio_objetivo(sim, ret_obj)
            if res_obj is None:
                st.warning("No se puede alcanzar ese retorno con los activos seleccionados.")
            else:
                st.plotly_chart(
                    fig_pesos(res_obj["pesos"], tickers_ok,
                              f"Portafolio para {ret_obj:.1%}/año"),
                    use_container_width=True,
                )
                c1, c2 = st.columns(2)
                c1.metric("Riesgo estimado",   f"{res_obj['vol']:.1%}")
                c2.metric("Retorno estimado",  f"{res_obj['retorno']:+.1%}")

    # ── Interpretación humana ─────────────────────────────────
    st.markdown("---")
    st.markdown("#### ¿Qué nos dice el análisis?")
    col_a, col_b = st.columns(2)
    for i, m in enumerate(msgs):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")

    # ── Descarga ──────────────────────────────────────────────
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    _metricas = [
        {"label": "Activos",                      "valor": ", ".join(tickers_ok)},
        {"label": "MaxSharpe — Retorno/año",      "valor": f"{ms['retorno']:+.1%}"},
        {"label": "MaxSharpe — Riesgo/año",       "valor": f"{ms['vol']:.1%}"},
        {"label": "MaxSharpe — Sharpe",           "valor": f"{ms['sharpe']:.3f}"},
        {"label": "Conservador — Retorno/año",    "valor": f"{mvp['retorno']:+.1%}"},
        {"label": "Conservador — Riesgo/año",     "valor": f"{mvp['vol']:.1%}"},
        {"label": "Conservador — Sharpe",         "valor": f"{mvp['sharpe']:.3f}"},
    ]

    # Tabla de pesos
    _df_pesos = pd.DataFrame({
        "Activo":                  tickers_ok,
        "Peso MaxSharpe (%)":      [f"{w:.1%}" for w in ms["pesos"]],
        "Peso Conservador (%)":    [f"{w:.1%}" for w in mvp["pesos"]],
    })

    # Tabla de correlaciones
    _df_corr = rend.corr().round(4).reset_index()
    _df_corr.columns = [str(c) for c in _df_corr.columns]

    html_report = generar_html(
        modulo="Módulo 6 — Portafolio Markowitz",
        ticker=", ".join(tickers_ok),
        periodo=PERIODOS[periodo_sel],
        metricas=_metricas,
        secciones=[
            {"titulo": "¿En qué estoy invirtiendo? (Máximo Sharpe)",
             "caption": "Distribución óptima que maximiza el retorno por unidad de riesgo.",
             "fig": _fig_pesos_ms},
            {"titulo": "¿En qué estoy invirtiendo? (Portafolio Conservador)",
             "caption": "Distribución óptima que minimiza el riesgo total.",
             "fig": _fig_pesos_mvp},
            {"titulo": "Todos los portafolios posibles (Frontera Eficiente)",
             "caption": "Los puntos arriba-izquierda son los mejores. Las estrellas son los portafolios óptimos.",
             "fig": _fig_frontera},
        ],
        interpretaciones=msgs,
        tablas=[
            {"titulo": "Distribución de pesos",   "df": _df_pesos},
            {"titulo": "Correlación entre activos","df": _df_corr},
        ],
    )
    excel_bytes = generar_excel(
        modulo="Módulo 6 — Portafolio Markowitz",
        ticker=", ".join(tickers_ok),
        metricas=_metricas,
        tablas=[
            {"titulo": "Pesos portafolios", "df": _df_pesos},
            {"titulo": "Correlaciones",     "df": _df_corr},
        ],
        interpretaciones=msgs,
    )
    seccion_descarga(html_report, excel_bytes, "_".join(tickers_ok[:3]), "M6_Markowitz")
