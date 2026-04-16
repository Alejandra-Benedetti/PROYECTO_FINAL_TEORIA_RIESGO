# ============================================================
# modules/modulo_comparacion.py
# RiskLab USTA — Comparación y Ranking Final
# ============================================================
# Consolida métricas de todos los módulos, normaliza Min-Max,
# calcula Score Global ponderado y genera ranking de activos.
# Visualizaciones: barras, heatmap, radar, base 100.
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from scipy import stats

try:
    from arch import arch_model as _arch_model
    _ARCH_OK = True
except ImportError:
    _ARCH_OK = False

_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
)

BENCHMARK = "^GSPC"

_PALETTE = [
    "#4fc3f7", "#ef5350", "#66bb6a", "#ffd54f",
    "#ce93d8", "#ffcc80", "#80cbc4", "#f48fb1", "#a5d6a7",
]

# ─────────────────────────────────────────────────────────────
# HELPERS DE CÁLCULO
# ─────────────────────────────────────────────────────────────

def _log_ret(s: pd.Series) -> pd.Series:
    return np.log(s / s.shift(1)).dropna()


def _var_hist(ret: pd.Series, conf: float = 0.95) -> float:
    return float(np.percentile(ret, (1 - conf) * 100))


def _cvar_hist(ret: pd.Series, conf: float = 0.95) -> float:
    v = _var_hist(ret, conf)
    tail = ret[ret <= v]
    return float(tail.mean()) if len(tail) > 0 else v


def _max_drawdown(ret: pd.Series) -> float:
    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    return float(dd.min())


def _beta_alpha(ret: pd.Series, ret_bench: pd.Series, rf_d: float):
    """Devuelve (beta, alpha_jensen_anual) vs benchmark."""
    if ret_bench is None or ret_bench.empty:
        return 1.0, 0.0
    al = pd.concat([ret, ret_bench], axis=1).dropna()
    if len(al) < 20:
        return 1.0, 0.0
    rp = al.iloc[:, 0]
    rb = al.iloc[:, 1]
    beta, alpha_d, _, _, _ = stats.linregress(rb.values, rp.values)
    alpha_j = float((alpha_d + rf_d * (1 - beta)) * 252)
    return float(beta), alpha_j


def _garch_sigma(ret: pd.Series) -> float:
    """
    Volatilidad condicional GARCH(1,1) más reciente (anualizada).
    Fallback: volatilidad histórica ewm si arch no disponible.
    """
    r = ret * 100  # escalar para estabilidad numérica
    if _ARCH_OK and len(r) >= 60:
        try:
            res = _arch_model(r, vol="GARCH", p=1, q=1).fit(disp="off")
            # última varianza condicional → anualizar
            sigma_d = float(np.sqrt(res.conditional_volatility.iloc[-1])) / 100
            return sigma_d * np.sqrt(252)
        except Exception:
            pass
    # fallback: EWMA (λ=0.94)
    ewm_var = r.ewm(com=0.94 / (1 - 0.94)).var().dropna()
    if len(ewm_var) > 0:
        return float(np.sqrt(ewm_var.iloc[-1])) / 100 * np.sqrt(252)
    return float(ret.std() * np.sqrt(252))


def _señal_compuesta(close: pd.Series) -> int:
    """
    Voto mayoritario entre 3 indicadores técnicos.
    +1 COMPRA | -1 VENTA | 0 NEUTRAL
    """
    signals = []

    # ── RSI 14 ──────────────────────────────────────────────
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rsi_s = (100 - 100 / (1 + gain / loss)).dropna()
    if len(rsi_s) > 0:
        rsi_val = float(rsi_s.iloc[-1])
        signals.append(1 if rsi_val < 30 else (-1 if rsi_val > 70 else 0))

    # ── MACD ─────────────────────────────────────────────────
    macd_line = close.ewm(span=12).mean() - close.ewm(span=26).mean()
    sig_line  = macd_line.ewm(span=9).mean()
    hist      = (macd_line - sig_line).dropna()
    if len(hist) >= 2:
        signals.append(1 if float(hist.iloc[-1]) > 0 else
                       (-1 if float(hist.iloc[-1]) < 0 else 0))

    # ── SMA Golden/Death Cross ───────────────────────────────
    sma50  = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    cross  = (sma50 - sma200).dropna()
    if len(cross) > 0:
        signals.append(1 if float(cross.iloc[-1]) > 0 else -1)

    if not signals:
        return 0
    n_c = signals.count(1)
    n_v = signals.count(-1)
    return 1 if n_c > n_v else (-1 if n_v > n_c else 0)


def _calcular_metricas(ticker: str, close: pd.Series,
                       ret_bench: pd.Series, rf_d: float) -> dict:
    """Calcula todas las métricas para un activo."""
    ret = _log_ret(close)

    n          = len(ret)
    ret_total  = float((1 + ret).prod() - 1)
    ret_anual  = float((1 + ret_total) ** (252 / n) - 1) if n > 0 else 0.0
    vol_anual  = float(ret.std() * np.sqrt(252))
    sharpe     = float((ret.mean() - rf_d) / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    neg_ret    = ret[ret < rf_d]
    sortino    = float((ret.mean() - rf_d) / neg_ret.std() * np.sqrt(252)) \
                 if len(neg_ret) > 1 else 0.0
    var_95     = _var_hist(ret, 0.95)
    cvar_95    = _cvar_hist(ret, 0.95)
    mdd        = _max_drawdown(ret)
    beta, alpha_j = _beta_alpha(ret, ret_bench, rf_d)
    senal      = _señal_compuesta(close)
    garch_s    = _garch_sigma(ret)

    return {
        "Ticker":        ticker,
        "Ret. Total":    ret_total,
        "Ret. Anual":    ret_anual,
        "Vol. Anual":    vol_anual,
        "GARCH σ":       garch_s,
        "Sharpe":        sharpe,
        "Sortino":       sortino,
        "VaR 95%":       var_95,
        "CVaR 95%":      cvar_95,
        "Max Drawdown":  mdd,
        "Beta":          beta,
        "Alpha (J)":     alpha_j,
        "Senal":         senal,
    }


# ─────────────────────────────────────────────────────────────
# NORMALIZACIÓN Y SCORE
# ─────────────────────────────────────────────────────────────

def _mm(series: pd.Series, invert: bool = False) -> pd.Series:
    """Min-Max normalization. invert=True: menor valor = mayor score."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.5, index=series.index)
    norm = (series - mn) / (mx - mn)
    return 1 - norm if invert else norm


def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    n = df.copy()
    for col in ["Ret. Total", "Ret. Anual", "Sharpe", "Sortino", "Alpha (J)", "Senal"]:
        if col in n.columns:
            n[col] = _mm(n[col], invert=False)
    for col in ["Vol. Anual", "GARCH σ", "Beta"]:
        if col in n.columns:
            n[col] = _mm(n[col], invert=True)
    # VaR/CVaR/MDD son negativos: mayor abs = mayor riesgo = peor
    for col in ["VaR 95%", "CVaR 95%", "Max Drawdown"]:
        if col in n.columns:
            n[col] = _mm(-n[col], invert=True)
    return n


def _score_global(df_norm: pd.DataFrame, pesos: dict) -> pd.Series:
    total_w = sum(pesos.values())
    if total_w == 0:
        return pd.Series(0.0, index=df_norm.index)
    score = pd.Series(0.0, index=df_norm.index)
    for col, w in pesos.items():
        if col in df_norm.columns:
            score += (w / total_w) * df_norm[col]
    return score


# ─────────────────────────────────────────────────────────────
# VISUALIZACIONES
# ─────────────────────────────────────────────────────────────

def _fig_ranking(df: pd.DataFrame) -> go.Figure:
    medal = ["#ffd700", "#c0c0c0", "#cd7f32"]
    colors = medal[:min(3, len(df))] + [_PALETTE[3]] * max(0, len(df) - 3)

    fig = go.Figure(go.Bar(
        x=df["Ticker"].tolist(),
        y=df["Score"].tolist(),
        marker_color=colors,
        text=[f"{s:.4f}" for s in df["Score"]],
        textposition="outside",
    ))
    fig.update_layout(
        **_DARK,
        title="Ranking Global — Score Ponderado",
        xaxis_title="Activo",
        yaxis_title="Score (0 - 1)",
        yaxis_range=[0, 1.15],
        height=400,
    )
    return fig


def _fig_heatmap(df_raw: pd.DataFrame) -> go.Figure:
    cols = ["Ret. Anual", "Vol. Anual", "GARCH σ", "Sharpe", "Sortino",
            "VaR 95%", "CVaR 95%", "Max Drawdown", "Beta", "Alpha (J)"]
    cols = [c for c in cols if c in df_raw.columns]

    sub = df_raw.set_index("Ticker")[cols]
    sub_n = sub.apply(lambda x: _mm(x))

    text_matrix = [
        [
            f"{sub.iloc[r, c]:.3f}" if abs(sub.iloc[r, c]) < 100 else f"{sub.iloc[r, c]:.1f}"
            for c in range(len(cols))
        ]
        for r in range(len(sub))
    ]

    fig = go.Figure(go.Heatmap(
        z=sub_n.values.tolist(),
        x=cols,
        y=sub.index.tolist(),
        text=text_matrix,
        texttemplate="%{text}",
        colorscale="RdYlGn",
        showscale=True,
        zmin=0, zmax=1,
    ))
    fig.update_layout(
        **_DARK,
        title="Heatmap Comparativo de Metricas",
        height=max(300, 80 * len(sub) + 120),
        xaxis_tickangle=-25,
    )
    return fig


def _fig_radar(df_norm: pd.DataFrame) -> go.Figure:
    dims = ["Ret. Anual", "Vol. Anual", "Sharpe", "Alpha (J)", "Senal"]
    dims = [d for d in dims if d in df_norm.columns]
    if not dims:
        return go.Figure()
    dims_closed = dims + [dims[0]]

    df_idx = df_norm.set_index("Ticker")
    fig = go.Figure()

    for i, tk in enumerate(df_idx.index):
        vals = [float(df_idx.loc[tk, d]) for d in dims]
        vals_closed = vals + [vals[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals_closed,
            theta=dims_closed,
            fill="toself",
            name=tk,
            opacity=0.75,
            line=dict(color=_PALETTE[i % len(_PALETTE)], width=2),
        ))

    fig.update_layout(
        **_DARK,
        polar=dict(
            radialaxis=dict(
                visible=True, range=[0, 1],
                showticklabels=False,
                gridcolor="rgba(255,255,255,0.12)",
            ),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.12)"),
            bgcolor="rgba(0,0,0,0)",
        ),
        title="Radar Comparativo - Metricas Normalizadas",
        height=500,
        legend=dict(orientation="h", y=-0.08),
    )
    return fig


def _fig_base100(datos: pd.DataFrame, tickers: list) -> go.Figure:
    fig = go.Figure()
    for i, tk in enumerate(tickers):
        if tk not in datos.columns:
            continue
        ret = _log_ret(datos[tk])
        cum = (1 + ret).cumprod() * 100
        fig.add_trace(go.Scatter(
            x=cum.index, y=cum.values,
            name=tk,
            line=dict(color=_PALETTE[i % len(_PALETTE)], width=2),
        ))
    fig.add_hline(y=100, line_dash="dot",
                  line_color="rgba(255,255,255,0.25)", line_width=1)
    fig.update_layout(
        **_DARK,
        title="Rendimiento Acumulado - Base 100",
        yaxis_title="Valor (base 100)",
        height=420,
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def _fig_score_breakdown(df_norm: pd.DataFrame, pesos: dict) -> go.Figure:
    valid_cols = [c for c in pesos if c in df_norm.columns]
    total_w = sum(pesos[c] for c in valid_cols)
    if total_w == 0:
        return go.Figure()
    tickers = df_norm["Ticker"].tolist()

    fig = go.Figure()
    for i, col in enumerate(valid_cols):
        contrib = []
        for tk in tickers:
            row = df_norm[df_norm["Ticker"] == tk]
            val = float(row[col].iloc[0]) if len(row) > 0 else 0.0
            contrib.append((pesos[col] / total_w) * val)
        fig.add_trace(go.Bar(
            x=tickers,
            y=contrib,
            name=col,
            marker_color=_PALETTE[i % len(_PALETTE)],
        ))

    fig.update_layout(
        **_DARK,
        barmode="stack",
        title="Descomposicion del Score por Dimension",
        yaxis_title="Contribucion al Score",
        height=380,
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# INTERPRETACIÓN AUTOMÁTICA
# ─────────────────────────────────────────────────────────────

_SENAL_TXT = {1: "COMPRA", -1: "VENTA", 0: "NEUTRAL"}


def _interpretar(df_raw: pd.DataFrame, df_ranked: pd.DataFrame) -> list:
    msgs = []
    top  = df_ranked.iloc[0]
    last = df_ranked.iloc[-1]

    msgs.append(
        f"**{top['Ticker']}** lidera el ranking con score **{top['Score']:.4f}**, "
        f"destacando en retorno anual ({top['Ret. Anual']:+.2%}) "
        f"y Sharpe ({top['Sharpe']:.2f})."
    )

    if len(df_ranked) > 1:
        second = df_ranked.iloc[1]
        msgs.append(
            f"**{second['Ticker']}** ocupa el segundo lugar (score {second['Score']:.4f}), "
            "ofreciendo un balance competitivo de riesgo-retorno."
        )

    if last["Alpha (J)"] < 0:
        msgs.append(
            f"**{last['Ticker']}** muestra el menor desempeño global "
            f"(score {last['Score']:.4f}); alpha negativo ({last['Alpha (J)']:+.2%}) "
            "indica bajo rendimiento ajustado por riesgo."
        )

    compras = df_ranked[df_ranked["Senal"] == 1]["Ticker"].tolist()
    ventas  = df_ranked[df_ranked["Senal"] == -1]["Ticker"].tolist()
    if compras:
        msgs.append(f"Señal técnica de **COMPRA**: {', '.join(compras)}.")
    if ventas:
        msgs.append(f"Señal técnica de **VENTA**: {', '.join(ventas)}.")

    max_vol = df_ranked.loc[df_ranked["Vol. Anual"].idxmax(), "Ticker"]
    min_vol = df_ranked.loc[df_ranked["Vol. Anual"].idxmin(), "Ticker"]
    msgs.append(
        f"Activo más volátil: **{max_vol}** — "
        f"menor volatilidad (perfil conservador): **{min_vol}**."
    )

    best_sh = df_ranked.loc[df_ranked["Sharpe"].idxmax(), "Ticker"]
    msgs.append(
        f"Mejor Sharpe ratio: **{best_sh}** — mayor retorno ajustado por riesgo."
    )

    msgs.append(
        "Se recomienda priorizar activos con alto Sharpe y alpha positivo. "
        "Diversificar entre los mejor clasificados para optimizar el balance riesgo-retorno."
    )
    return msgs


# ─────────────────────────────────────────────────────────────
# FUNCIÓN PRINCIPAL STREAMLIT
# ─────────────────────────────────────────────────────────────

def contenido_comparacion():
    """Modulo Comparacion - Consolidacion y Ranking Final."""
    if st.session_state.get("datos") is None:
        st.warning("Primero carga datos en el módulo DATOS.")
        return

    datos: pd.DataFrame = st.session_state.datos
    periodo = st.session_state.get("periodo_activo", "2y")

    st.markdown("### Consolidacion y Ranking de Activos")
    st.caption(
        "Integra métricas de todos los módulos, normaliza con Min-Max "
        "y genera un score global ponderado para comparar activos."
    )

    # ── Selección de activos ─────────────────────────────────
    activos_disp = [c for c in datos.columns if c != BENCHMARK]
    if len(activos_disp) < 2:
        st.warning("Se requieren al menos 2 activos (sin benchmark) para la comparación.")
        return

    # Preservar selección previa; descartar opciones que ya no existen
    _ckey = "comp_sel_activos"
    if _ckey in st.session_state:
        _prev = [x for x in st.session_state[_ckey] if x in activos_disp]
        if _prev:
            st.session_state[_ckey] = _prev

    sel = st.multiselect(
        "Activos a comparar:",
        options=activos_disp,
        default=activos_disp,
        key=_ckey,
    )
    if len(sel) < 2:
        st.info("Selecciona al menos 2 activos.")
        return

    # ── Pesos del score ──────────────────────────────────────
    with st.expander("Ajustar pesos del Score Global", expanded=False):
        col_w = st.columns(5)
        labels_w = ["Rendimiento", "Riesgo (Vol)", "Sharpe", "Alpha", "Senales"]
        defaults  = [25, 25, 20, 15, 15]
        w_vals = [
            col_w[i].slider(labels_w[i], 0, 50, defaults[i], 5, key=f"comp_w_{i}")
            for i in range(5)
        ]
        total_w = sum(w_vals)
        st.caption(f"Total pesos: {total_w}% (se normaliza automaticamente)")
        if total_w == 0:
            st.warning("Los pesos no pueden sumar 0.")
            return

    pesos = {
        "Ret. Anual": w_vals[0],
        "Vol. Anual": w_vals[1],
        "Sharpe":     w_vals[2],
        "Alpha (J)":  w_vals[3],
        "Senal":      w_vals[4],
    }

    # ── Tasa libre de riesgo ─────────────────────────────────
    rf_anual = 0.0525
    try:
        irx = yf.download("^IRX", period="5d", auto_adjust=True, progress=False)
        if isinstance(irx.columns, pd.MultiIndex):
            irx.columns = irx.columns.droplevel("Ticker")
        if not irx.empty:
            rf_anual = float(irx["Close"].squeeze().dropna().iloc[-1]) / 100
    except Exception:
        pass
    rf_d = rf_anual / 252

    # ── Retornos benchmark ───────────────────────────────────
    if BENCHMARK in datos.columns:
        ret_bench = _log_ret(datos[BENCHMARK])
    else:
        try:
            df_b = yf.download(BENCHMARK, period=periodo, auto_adjust=True, progress=False)
            if isinstance(df_b.columns, pd.MultiIndex):
                df_b.columns = df_b.columns.droplevel("Ticker")
            ret_bench = _log_ret(df_b["Close"].squeeze().dropna())
        except Exception:
            ret_bench = pd.Series(dtype=float)

    # ── Calcular métricas ────────────────────────────────────
    with st.spinner("Calculando metricas para todos los activos..."):
        registros = []
        for tk in sel:
            if tk not in datos.columns:
                continue
            close = datos[tk].dropna()
            if len(close) < 30:
                continue
            registros.append(_calcular_metricas(tk, close, ret_bench, rf_d))

    if not registros:
        st.error("No se pudieron calcular métricas.")
        return

    df_raw = pd.DataFrame(registros).reset_index(drop=True)

    # ── Normalizar y score ───────────────────────────────────
    df_norm           = _normalizar(df_raw.copy())
    df_norm["Ticker"] = df_raw["Ticker"].values
    score_vals        = _score_global(df_norm.drop(columns=["Ticker"]), pesos)
    df_raw["Score"]   = score_vals.values
    df_norm["Score"]  = score_vals.values

    df_ranked = df_raw.sort_values("Score", ascending=False).reset_index(drop=True)

    # ── Tabla de ranking ─────────────────────────────────────
    st.markdown("#### Ranking Global de Activos")

    df_disp = df_ranked.copy()
    df_disp.insert(0, "Ranking", [f"#{i+1}" for i in range(len(df_disp))])
    df_disp["Score"]        = df_disp["Score"].map(lambda x: f"{x:.4f}")
    df_disp["Ret. Anual"]   = df_disp["Ret. Anual"].map(lambda x: f"{x:+.2%}")
    df_disp["Ret. Total"]   = df_disp["Ret. Total"].map(lambda x: f"{x:+.2%}")
    df_disp["Vol. Anual"]   = df_disp["Vol. Anual"].map(lambda x: f"{x:.2%}")
    df_disp["GARCH σ"]      = df_disp["GARCH σ"].map(lambda x: f"{x:.2%}")
    df_disp["Sharpe"]       = df_disp["Sharpe"].map(lambda x: f"{x:.3f}")
    df_disp["Sortino"]      = df_disp["Sortino"].map(lambda x: f"{x:.3f}")
    df_disp["Alpha (J)"]    = df_disp["Alpha (J)"].map(lambda x: f"{x:+.2%}")
    df_disp["VaR 95%"]      = df_disp["VaR 95%"].map(lambda x: f"{x:.3%}")
    df_disp["CVaR 95%"]     = df_disp["CVaR 95%"].map(lambda x: f"{x:.3%}")
    df_disp["Max Drawdown"] = df_disp["Max Drawdown"].map(lambda x: f"{x:.2%}")
    df_disp["Beta"]         = df_disp["Beta"].map(lambda x: f"{x:.3f}")
    df_disp["Senal"]        = df_disp["Senal"].map(_SENAL_TXT)

    show_cols = ["Ranking", "Ticker", "Score", "Ret. Anual", "Vol. Anual",
                 "GARCH σ", "Sharpe", "Alpha (J)", "VaR 95%", "Max Drawdown", "Beta", "Senal"]
    st.dataframe(df_disp[show_cols], use_container_width=True, hide_index=True)

    # ── Gráficos ─────────────────────────────────────────────
    st.plotly_chart(_fig_ranking(df_ranked), use_container_width=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Base 100", "Heatmap", "Radar", "Score por Dimension"])
    with tab1:
        st.plotly_chart(_fig_base100(datos, sel), use_container_width=True)
    with tab2:
        st.plotly_chart(_fig_heatmap(df_raw), use_container_width=True)
    with tab3:
        st.plotly_chart(_fig_radar(df_norm), use_container_width=True)
    with tab4:
        st.plotly_chart(_fig_score_breakdown(df_norm, pesos), use_container_width=True)

    # ── Interpretación ───────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Interpretacion Estrategica")
    interp_msgs = _interpretar(df_raw, df_ranked)
    for msg in interp_msgs:
        st.markdown(f"- {msg}")

    # ── Tabla completa ───────────────────────────────────────
    with st.expander("Tabla completa de metricas", expanded=False):
        st.dataframe(df_disp.drop(columns=["Ranking"]),
                     use_container_width=True, hide_index=True)

    # ── Descarga ──────────────────────────────────────────────
    from utils.reporte import generar_html, generar_excel, seccion_descarga

    _fig_rank   = _fig_ranking(df_ranked)
    _fig_heat   = _fig_heatmap(df_raw)
    _fig_radar_dl = _fig_radar(df_norm)
    _fig_b100   = _fig_base100(datos, sel)
    _fig_score  = _fig_score_breakdown(df_norm, pesos)

    _interps_comp = [
        {"titulo": f"#{i+1}", "detalle": msg.replace("**", ""), "tipo": "info"}
        for i, msg in enumerate(interp_msgs)
    ]
    _metricas_comp = [
        {"label": f"#{i+1} Ranking",   "valor": row["Ticker"]}
        for i, row in df_ranked.iterrows()
    ] + [
        {"label": "Mejor Sharpe",      "valor": df_ranked.loc[df_ranked["Sharpe"].idxmax(), "Ticker"]},
        {"label": "Menor riesgo",      "valor": df_ranked.loc[df_ranked["Vol. Anual"].idxmin(), "Ticker"]},
        {"label": "Mejor Alpha",       "valor": df_ranked.loc[df_ranked["Alpha (J)"].idxmax(), "Ticker"]},
    ]

    html_report = generar_html(
        modulo="Comparación y Ranking Final",
        ticker=", ".join(sel),
        periodo=periodo,
        metricas=_metricas_comp,
        secciones=[
            {"titulo": "Ranking Global — Score Ponderado",
             "caption": "Barras doradas = 1er lugar. Score entre 0 y 1.",
             "fig": _fig_rank},
            {"titulo": "Rendimiento Acumulado — Base 100",
             "caption": "Comparativa del precio normalizado a 100 al inicio del periodo.",
             "fig": _fig_b100},
            {"titulo": "Heatmap Comparativo de Métricas",
             "caption": "Verde = mejor rendimiento relativo. Rojo = peor.",
             "fig": _fig_heat},
            {"titulo": "Radar Comparativo",
             "caption": "Métricas normalizadas 0-1. Mayor área = mejor perfil general.",
             "fig": _fig_radar_dl},
            {"titulo": "Descomposición del Score",
             "caption": "Contribución de cada dimensión al score final.",
             "fig": _fig_score},
        ],
        interpretaciones=_interps_comp,
        tablas=[{"titulo": "Ranking completo de activos", "df": df_disp.drop(columns=["Ranking"])}],
    )
    excel_bytes = generar_excel(
        modulo="Comparación y Ranking Final",
        ticker=", ".join(sel),
        metricas=_metricas_comp,
        tablas=[{"titulo": "Ranking activos", "df": df_disp.drop(columns=["Ranking"])}],
        interpretaciones=_interps_comp,
    )

    # Per-ticker: métricas individuales sin gráficos
    _per_ticker_comp = {}
    for _, row in df_ranked.iterrows():
        tk = row["Ticker"]
        _met_tk = [
            {"label": "Ranking",         "valor": f"#{df_ranked.index[df_ranked['Ticker']==tk][0]+1}"},
            {"label": "Score global",    "valor": f"{row['Score']:.4f}"},
            {"label": "Retorno anual",   "valor": f"{row['Ret. Anual']:+.2%}"},
            {"label": "Volatilidad",     "valor": f"{row['Vol. Anual']:.2%}"},
            {"label": "Sharpe",          "valor": f"{row['Sharpe']:.3f}"},
            {"label": "Alpha Jensen",    "valor": f"{row['Alpha (J)']:+.2%}"},
            {"label": "VaR 95%",         "valor": f"{row['VaR 95%']:.3%}"},
            {"label": "Max Drawdown",    "valor": f"{row['Max Drawdown']:.2%}"},
            {"label": "Beta",            "valor": f"{row['Beta']:.3f}"},
            {"label": "Señal técnica",   "valor": _SENAL_TXT.get(row["Senal"], "NEUTRAL")},
        ]
        _df_tk_row = df_disp[df_disp["Ticker"] == tk]
        _html_tk = generar_html(
            modulo=f"Comparación | {tk}",
            ticker=tk,
            periodo=periodo,
            metricas=_met_tk,
            secciones=[
                {"titulo": f"{tk} — Base 100 vs todos los activos",
                 "fig": _fig_b100},
            ],
            interpretaciones=_interps_comp[:3],
            tablas=[{"titulo": "Tabla completa de activos", "df": df_disp.drop(columns=["Ranking"])}],
        )
        _excel_tk = generar_excel(
            modulo=f"Comparación | {tk}",
            ticker=tk,
            metricas=_met_tk,
            tablas=[{"titulo": "Tabla ranking", "df": df_disp.drop(columns=["Ranking"])}],
            interpretaciones=_interps_comp[:3],
        )
        _per_ticker_comp[tk] = {"html": _html_tk, "excel": _excel_tk}

    seccion_descarga(
        html_report, excel_bytes,
        "_".join(sel[:4]), "Comparacion",
        per_ticker=_per_ticker_comp,
    )

    # ── Fórmulas ─────────────────────────────────────────────
    with st.expander("Metodologia y Formulas", expanded=False):
        st.markdown(r"""
**Score Global (ponderado)**
$$\text{Score} = \sum_{i} w_i \cdot X_i^{\text{norm}}, \quad \sum w_i = 1$$

| Dimension | Peso default | Direccion |
|---|---|---|
| Rendimiento Anual | 25% | Mayor = mejor |
| Volatilidad | 25% | Menor = mejor |
| Sharpe Ratio | 20% | Mayor = mejor |
| Alpha de Jensen | 15% | Mayor = mejor |
| Senal Tecnica | 15% | Compra = mejor |

*GARCH σ se muestra como metrica informativa (no entra en el score). Se calcula con GARCH(1,1) o EWMA como fallback.*

**GARCH(1,1)**
$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

**Normalizacion Min-Max**
$$X_{\text{norm}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}}$$

*Para metricas de riesgo (Vol, VaR, CVaR, MDD) se invierte la escala.*

**Alpha de Jensen**
$$\alpha_J = R_p - \left[R_f + \beta(R_m - R_f)\right]$$

**Sharpe Ratio**
$$S = \frac{R_p - R_f}{\sigma_p} \times \sqrt{252}$$

**Senal Tecnica** — votacion mayoritaria: RSI, MACD, SMA Golden/Death Cross.
""")
