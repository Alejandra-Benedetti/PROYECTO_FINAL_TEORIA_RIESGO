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
    """Señales interpretativas sobre el portafolio."""
    msgs = []
    mvp  = opt["mvp"]
    ms   = opt["maxsr"]
    corr = rendimientos.corr()
    n    = len(sim["tickers"])

    # Diversificación (correlación media)
    triu = corr.values[np.triu_indices(n, k=1)]
    corr_media = float(triu.mean())

    if corr_media < 0.3:
        msgs.append({"titulo": f"🟢 Alta diversificación (ρ media = {corr_media:.3f})",
                     "detalle": "Los activos tienen baja correlación entre sí. El portafolio se beneficia enormemente de la diversificación.",
                     "tipo": "success"})
    elif corr_media < 0.6:
        msgs.append({"titulo": f"🟡 Diversificación moderada (ρ media = {corr_media:.3f})",
                     "detalle": "Correlaciones medias. Existe reducción de riesgo pero limitada.",
                     "tipo": "info"})
    else:
        msgs.append({"titulo": f"🔴 Baja diversificación (ρ media = {corr_media:.3f})",
                     "detalle": "Alta correlación entre activos. La diversificación es escasa.",
                     "tipo": "error"})

    # Reducción de riesgo vs assets individuales
    vols_ind = (rendimientos.std() * np.sqrt(252)).values
    vol_media_ind = float(vols_ind.mean())
    reduccion = (vol_media_ind - mvp["vol"]) / vol_media_ind

    msgs.append({"titulo": f"📉 Reducción de riesgo: {reduccion:.1%}",
                 "detalle": (f"El MVP reduce la volatilidad de {vol_media_ind:.2%} (promedio individual) "
                             f"a {mvp['vol']:.2%}."),
                 "tipo": "success" if reduccion > 0.1 else "info"})

    # MVP vs MaxSR
    msgs.append({"titulo": f"⭐ Max Sharpe: {ms['sharpe']:.4f}",
                 "detalle": (f"Retorno {ms['retorno']:+.2%} con volatilidad {ms['vol']:.2%}. "
                             f"Mejor relación riesgo-retorno del universo analizado."),
                 "tipo": "success"})

    msgs.append({"titulo": f"🔵 Mín. Varianza: σ = {mvp['vol']:.2%}",
                 "detalle": (f"Retorno {mvp['retorno']:+.2%}. Portafolio de menor riesgo posible "
                             "sin ventas en corto."),
                 "tipo": "info"})

    # Activo dominante en MaxSR
    tk_dom  = sim["tickers"][np.argmax(ms["pesos"])]
    w_dom   = float(np.max(ms["pesos"]))
    if w_dom > 0.5:
        msgs.append({"titulo": f"⚠️ Concentración en {tk_dom} ({w_dom:.1%})",
                     "detalle": "El portafolio óptimo está muy concentrado en un activo. "
                                "Considera imponer límites máximos por activo.",
                     "tipo": "warning"})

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

    st.info(f"**Rf = {rf:.4%}** (^IRX)  |  {len(tickers_ok)} activos  |  {n_sims:,} simulaciones")

    # ── Fórmulas ──────────────────────────────────────────────
    with st.expander("Fórmulas de Markowitz", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Retorno del portafolio**")
            st.latex(r"E(R_p) = \sum_i w_i \cdot E(R_i)")
        with c2:
            st.markdown("**Varianza del portafolio**")
            st.latex(r"\sigma_p^2 = \mathbf{w}^\top \Sigma \mathbf{w}")
        with c3:
            st.markdown("**Sharpe Ratio**")
            st.latex(r"S = \frac{E(R_p) - R_f}{\sigma_p}")

    # ── Heatmap de correlación ────────────────────────────────
    st.markdown("---")
    st.markdown("#### Matriz de Correlaciones")
    corr = rend.corr()
    triu = corr.values[np.triu_indices(len(tickers_ok), k=1)]
    st.info(f"Correlación media entre activos: **{triu.mean():.3f}** "
            f"(rango: {triu.min():.3f} – {triu.max():.3f})")
    st.plotly_chart(fig_heatmap(rend), use_container_width=True)

    # ── Frontera eficiente ────────────────────────────────────
    st.markdown("#### Frontera Eficiente")
    st.plotly_chart(fig_frontera(sim, opt), use_container_width=True)

    # ── Portafolios óptimos ───────────────────────────────────
    st.markdown("---")
    st.markdown("#### Portafolios Óptimos")
    mvp = opt["mvp"]
    ms  = opt["maxsr"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("MVP — Volatilidad",  f"{mvp['vol']:.2%}")
    c2.metric("MVP — Retorno",      f"{mvp['retorno']:+.2%}")
    c3.metric("MVP — Sharpe",       f"{mvp['sharpe']:.4f}")
    c4.metric("MaxSR — Volatilidad",f"{ms['vol']:.2%}")
    c5.metric("MaxSR — Retorno",    f"{ms['retorno']:+.2%}")
    c6.metric("MaxSR — Sharpe",     f"{ms['sharpe']:.4f}")

    # Tortas de composición
    col_mvp, col_ms = st.columns(2)
    with col_mvp:
        st.plotly_chart(fig_torta(mvp["pesos"], tickers_ok,
                                  "Mínima Varianza (MVP)"),
                        use_container_width=True)
    with col_ms:
        st.plotly_chart(fig_torta(ms["pesos"], tickers_ok,
                                  "Máximo Sharpe (MaxSR)"),
                        use_container_width=True)

    # Tablas de pesos
    st.markdown("#### Composición Detallada")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown("**MVP — Mínima Varianza**")
        df_mvp = pd.DataFrame({
            "Activo": tickers_ok,
            "Peso (%)": [f"{w:.2%}" for w in mvp["pesos"]],
        })
        st.dataframe(df_mvp, use_container_width=True, hide_index=True)
    with col_t2:
        st.markdown("**MaxSR — Máximo Sharpe**")
        df_ms = pd.DataFrame({
            "Activo": tickers_ok,
            "Peso (%)": [f"{w:.2%}" for w in ms["pesos"]],
        })
        st.dataframe(df_ms, use_container_width=True, hide_index=True)

    # ── Portafolio por rendimiento objetivo (Nivel 5.0) ───────
    st.markdown("---")
    st.markdown("#### Portafolio por Rendimiento Objetivo")
    r_min = float(np.percentile(rend.mean() * 252, 20))
    r_max = float(np.percentile(rend.mean() * 252, 80))
    ret_obj = st.slider(
        "Rendimiento anual objetivo:",
        min_value=round(r_min, 3),
        max_value=round(r_max, 3),
        value=round((r_min + r_max) / 2, 3),
        step=0.005,
        format="%.1f%%",
        key="m6_ret_obj",
    )
    if st.button("Calcular portafolio para ese retorno", key="m6_btn_obj"):
        with st.spinner("Optimizando..."):
            res_obj = portafolio_objetivo(sim, ret_obj)
        if res_obj is None:
            st.warning("No se puede alcanzar ese rendimiento con los activos seleccionados sin ventas en corto.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Volatilidad", f"{res_obj['vol']:.2%}")
            c2.metric("Retorno",     f"{res_obj['retorno']:+.2%}")
            c3.metric("Sharpe",      f"{res_obj['sharpe']:.4f}")
            df_obj = pd.DataFrame({
                "Activo": tickers_ok,
                "Peso (%)": [f"{w:.2%}" for w in res_obj["pesos"]],
            })
            st.dataframe(df_obj, use_container_width=True, hide_index=True)

    # ── Interpretación ────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Interpretación Automática")
    msgs = interpretar(sim, opt, rend)
    col_a, col_b = st.columns(2)
    for i, m in enumerate(msgs):
        col = col_a if i % 2 == 0 else col_b
        fn  = {"success": col.success, "error": col.error,
               "warning": col.warning, "info": col.info}[m["tipo"]]
        fn(f"**{m['titulo']}**  \n{m['detalle']}")
