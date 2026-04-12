# ============================================================
# layouts/dashboard.py
# RiskLabUSTA — Plataforma Financiera Cuantitativa
# Diseño: Esferas circulares con modales interactivos
# Tema oscuro, línea de progreso animada, modales dinámicos
# ============================================================

import os as _os
import math
import time
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from utils.yahoo_finance_api import (
    descargar_datos,
    obtener_info_activo,
    validar_tickers_multiples,
    ACTIVOS_FIJOS,
    BENCHMARK,
    PERIODOS_DISPONIBLES,
)
from utils.calculations import (
    calcular_rendimientos,
    estadisticas_descriptivas,
    var_parametrico,
    var_historico,
    var_montecarlo,
    sharpe_ratio,
    sortino_ratio,
    volatilidad_anualizada,
    rendimiento_anualizado,
    calcular_sma,
    calcular_rsi,
    calcular_macd,
    calcular_bollinger,
    estimar_garch,
    calcular_capm,
    optimizar_portafolio,
    COMPRA, VENTA, NEUTRAL,
)

# ── Componente bidireccional de esferas ──────────────────────
_SPHERE_DIR = _os.path.normpath(_os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "..", "components", "esferas_widget"
))
_esferas_component = components.declare_component("esferas_widget", path=_SPHERE_DIR)

# ============================================================
# CSS - TEMA OSCURO CON ESFERAS
# ============================================================

CSS_DISENO = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

.stApp {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    font-family: 'Inter', sans-serif;
}

/* Titulo principal */
.titulo-principal {
    text-align: center;
    font-size: 2.2rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 8px;
    letter-spacing: -0.5px;
    text-shadow: 0 2px 10px rgba(0,0,0,0.3);
}

.subtitulo {
    text-align: center;
    font-size: 0.95rem;
    color: #a0aec0;
    margin-bottom: 40px;
}

/* Contenedor de esferas */
.esferas-container {
    position: relative;
    width: 600px;
    height: 600px;
    margin: 0 auto 40px auto;
}

/* SVG para línea de progreso */
.linea-progreso-svg {
    position: absolute;
    width: 600px;
    height: 600px;
    top: 0;
    left: 0;
    pointer-events: none;
    z-index: 1;
}

/* Esfera base */
.esfera {
    position: absolute;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #ffffff 0%, #e8e8e8 50%, #d0d0d0 100%);
    box-shadow: 
        0 8px 32px rgba(0,0,0,0.3),
        0 4px 16px rgba(0,0,0,0.2),
        inset 0 2px 8px rgba(255,255,255,0.5);
    cursor: pointer;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    border: 2px solid rgba(255,255,255,0.3);
    user-select: none;
    text-align: center;
    z-index: 10;
}

.esfera:hover {
    transform: scale(1.1);
    box-shadow: 
        0 12px 40px rgba(66, 153, 225, 0.4),
        0 6px 20px rgba(66, 153, 225, 0.3);
    z-index: 100;
}

.esfera.activa {
    background: radial-gradient(circle at 35% 35%, #667eea 0%, #764ba2 100%);
    border: 3px solid #667eea;
    box-shadow: 
        0 12px 40px rgba(102, 126, 234, 0.5),
        0 6px 20px rgba(102, 126, 234, 0.4),
        0 0 60px rgba(102, 126, 234, 0.3);
    transform: scale(1.05);
}

.esfera.completada {
    background: radial-gradient(circle at 35% 35%, #48bb78 0%, #38a169 100%);
    border: 3px solid #48bb78;
    box-shadow: 0 8px 32px rgba(72, 187, 120, 0.4);
}

/* Esfera central DATOS */
.esfera-datos {
    width: 120px;
    height: 120px;
    top: 240px;
    left: 240px;
    z-index: 20;
}

.esfera-datos .texto {
    font-size: 0.9rem;
    font-weight: 700;
    color: #1a1a2e;
    letter-spacing: 1px;
}

.esfera-datos.activa {
    background: radial-gradient(circle at 35% 35%, #667eea 0%, #764ba2 100%);
    box-shadow: 
        0 0 40px rgba(102, 126, 234, 0.6),
        0 0 80px rgba(102, 126, 234, 0.3);
}

.esfera-datos.activa .texto {
    color: #ffffff;
}

/* Esferas modulares */
.esfera-modulo {
    width: 90px;
    height: 90px;
}

.esfera-modulo .texto {
    font-size: 0.55rem;
    font-weight: 600;
    color: #2d3748;
    line-height: 1.2;
    padding: 0 4px;
}

.esfera-modulo.activa .texto,
.esfera-modulo.completada .texto {
    color: #ffffff;
}

.esfera-modulo .modulo-numero {
    font-size: 0.7rem;
    font-weight: 700;
    color: #4a5568;
    margin-bottom: 2px;
}

.esfera-modulo.activa .modulo-numero,
.esfera-modulo.completada .modulo-numero {
    color: #ffffff;
}

/* Indicador de carga */
.cargando-indicador {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 20px;
    height: 20px;
    border: 2px solid rgba(255,255,255,0.3);
    border-top: 2px solid #ffffff;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
}

@keyframes spin {
    0% { transform: translate(-50%, -50%) rotate(0deg); }
    100% { transform: translate(-50%, -50%) rotate(360deg); }
}

/* Barra de progreso inferior */
.progreso-inferior {
    width: 100%;
    max-width: 500px;
    margin: 0 auto 30px auto;
    text-align: center;
}

.progreso-label {
    font-size: 0.85rem;
    color: #a0aec0;
    margin-bottom: 8px;
    font-weight: 500;
}

.progreso-track {
    width: 100%;
    height: 8px;
    background: rgba(255,255,255,0.1);
    border-radius: 4px;
    overflow: hidden;
}

.progreso-fill {
    height: 100%;
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    border-radius: 4px;
    transition: width 0.8s ease;
    box-shadow: 0 0 10px rgba(102, 126, 234, 0.5);
}

/* Panel de contenido */
.panel-contenido {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border-radius: 16px;
    padding: 32px;
    margin: 20px 0;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}

.panel-contenido h3 {
    color: #ffffff;
    border-bottom: 2px solid #667eea;
    padding-bottom: 10px;
    margin-bottom: 20px;
}

/* Métricas */
.metrica-card {
    background: rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 16px;
    border: 1px solid rgba(255,255,255,0.1);
}

/* Streamlit overrides para tema oscuro */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
}

.stTextInput > div > div > input {
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    color: #ffffff;
    border-radius: 8px;
}

.stSelectbox > div > div {
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    color: #ffffff;
    border-radius: 8px;
}

.stDataFrame {
    background: rgba(255,255,255,0.05);
    border-radius: 8px;
}
</style>
"""

# ============================================================
# MAPA DE MODULOS Y PROGRESO
# ============================================================

MODULOS_MAP = {
    "datos":   ("DATOS — Yahoo Finance",               "contenido_datos"),
    "m1":      ("Modulo 1 — Analisis Tecnico",          "contenido_analisis_tecnico"),
    "m2":      ("Modulo 2 — Rendimientos",              "contenido_rendimientos"),
    "m3":      ("Modulo 3 — ARCH / GARCH",              "contenido_garch"),
    "m4":      ("Modulo 4 — CAPM y Beta",               "contenido_capm"),
    "m5":      ("Modulo 5 — VaR y CVaR",                "contenido_var_cvar"),
    "m6":      ("Modulo 6 — Optimizacion Markowitz",    "contenido_markowitz"),
    "m7":      ("Modulo 7 — Senales de Trading",        "contenido_senales"),
    "m8":      ("Modulo 8 — Macro y Benchmark",         "contenido_macro"),
}


# ============================================================
# CONTENIDO DE MODULOS
# ============================================================

def contenido_datos():
    """Descarga dinamica de cualquier ticker de Yahoo Finance."""

    st.markdown("### Descarga de Datos — Yahoo Finance")

    # ── Fila: input de tickers + selector de periodo ──────────
    col_t, col_p = st.columns([3, 1])
    with col_t:
        tickers_raw = st.text_input(
            "Tickers (separados por coma):",
            value=", ".join(ACTIVOS_FIJOS.keys()),
            placeholder="Ej: AAPL, MSFT, AMZN, BTC-USD",
            help=f"Cualquier símbolo de Yahoo Finance. El benchmark {BENCHMARK} se agrega automáticamente.",
            key="inp_tickers_datos",
        )
    with col_p:
        periodo_sel = st.selectbox(
            "Periodo:",
            options=list(PERIODOS_DISPONIBLES.keys()),
            index=list(PERIODOS_DISPONIBLES.keys()).index(
                st.session_state.get("periodo_activo", "2y")
            ),
            format_func=lambda k: PERIODOS_DISPONIBLES[k],
            key="sel_periodo_datos",
        )

    tickers_lista = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]

    if not tickers_lista:
        st.warning("Ingresa al menos un ticker.")
        return

    col_btn, col_hint = st.columns([2, 3])
    with col_btn:
        btn_dl = st.button("Descargar Datos", type="primary",
                           use_container_width=True, key="btn_dl_datos")
    with col_hint:
        st.caption(
            f"{len(tickers_lista)} activo(s)  |  "
            f"{PERIODOS_DISPONIBLES[periodo_sel]}  |  Benchmark: {BENCHMARK}"
        )

    # ── Descarga al presionar el botón ───────────────────────
    if btn_dl:
        barra  = st.progress(0, text="Conectando con Yahoo Finance...")
        estado = st.empty()

        # Validar tickers
        estado.info("Validando tickers...")
        barra.progress(10, text="Validando...")
        validacion = validar_tickers_multiples(tickers_lista)
        invalidos  = [t for t, ok in validacion.items() if not ok]

        # Descargar precios
        estado.info("Descargando precios históricos...")
        barra.progress(30, text="Descargando precios...")
        raw = descargar_datos(tickers=tickers_lista, periodo=periodo_sel)
        barra.progress(65, text="Procesando...")

        if raw is None or raw.empty:
            barra.empty(); estado.empty()
            st.error("No se pudieron descargar datos. Verifica los tickers y tu conexión.")
            return

        clean      = raw.ffill().bfill()
        tickers_ok = [t for t in tickers_lista if t in clean.columns]
        tickers_no = [t for t in tickers_lista if t not in clean.columns]

        # Obtener info de cada activo
        barra.progress(70, text="Obteniendo información de activos...")
        info_dict = {}
        activos_sin_bench = [t for t in tickers_ok if t != BENCHMARK]
        for i, tk in enumerate(activos_sin_bench):
            info_dict[tk] = obtener_info_activo(tk)
            pct = 70 + int(25 * (i + 1) / max(len(activos_sin_bench), 1))
            barra.progress(pct, text=f"Info: {tk}...")

        # Guardar en session_state
        st.session_state.datos          = clean
        st.session_state.info_activos   = info_dict
        st.session_state.periodo_activo = periodo_sel

        barra.progress(100, text="Completado.")
        time.sleep(0.3); barra.empty(); estado.empty()

        if tickers_no:  st.warning(f"No encontrados o sin datos: {', '.join(tickers_no)}")
        if invalidos:   st.warning(f"Datos limitados (pocos días): {', '.join(invalidos)}")
        st.success(
            f"Descarga exitosa — {len(clean):,} días hábiles  |  "
            f"{len(tickers_ok)} activo(s): {', '.join(tickers_ok)}"
        )

    # ── Mostrar resultado si ya hay datos ────────────────────
    if st.session_state.datos is None:
        st.info("Configura los tickers, selecciona el periodo y presiona Descargar Datos.")
        return

    datos       = st.session_state.datos
    info_activos= st.session_state.get("info_activos", {})
    periodo_txt = PERIODOS_DISPONIBLES.get(
        st.session_state.get("periodo_activo", "2y"), "2 años"
    )

    # Métricas generales
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Días hábiles", f"{len(datos):,}")
    c2.metric("Activos",      len(datos.columns))
    c3.metric("Inicio",       datos.index[0].strftime("%Y-%m-%d"))
    c4.metric("Fin",          datos.index[-1].strftime("%Y-%m-%d"))

    # Tarjetas de información por activo
    if info_activos:
        st.markdown("#### Información de Activos")
        cols_i = st.columns(min(len(info_activos), 3))
        for idx, (tk, info) in enumerate(info_activos.items()):
            mc = info.get("market_cap")
            mc_txt = f"${mc/1e9:.1f}B" if mc and mc > 0 else "N/D"
            with cols_i[idx % 3]:
                st.markdown(
                    f"**{tk}** — {info.get('nombre', tk)}  \n"
                    f"Sector: {info.get('sector','N/D')}  \n"
                    f"País: {info.get('pais','N/D')} | Moneda: {info.get('moneda','USD')}  \n"
                    f"Market Cap: {mc_txt}"
                )

    # Tabla resumen
    st.markdown("#### Resumen por Activo")
    resumen = []
    for tk in datos.columns:
        p1 = float(datos[tk].iloc[-1])
        p0 = float(datos[tk].iloc[0])
        r  = calcular_rendimientos(datos[tk])
        resumen.append({
            "Ticker":        tk,
            "Precio actual": f"${p1:,.2f}",
            "Retorno total": f"{(p1-p0)/p0:+.2%}",
            "Vol. anual":    f"{volatilidad_anualizada(r):.2%}",
            "Periodo":       periodo_txt,
        })
    st.dataframe(pd.DataFrame(resumen), use_container_width=True, hide_index=True)

    with st.expander("Vista previa de precios (últimas 5 filas)", expanded=False):
        st.dataframe(datos.tail(), use_container_width=True)


def contenido_analisis_tecnico():
    """Contenido del módulo Análisis Técnico."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    activo = st.selectbox("Seleccionar Activo:", list(datos.columns), key="activo_tecnico")
    precios = datos[activo]
    
    with st.spinner("Calculando indicadores técnicos..."):
        time.sleep(0.5)
        sma = calcular_sma(precios)
        rsi = calcular_rsi(precios)
        macd, macd_sig, _ = calcular_macd(precios)
        bb_up, bb_mid, bb_low = calcular_bollinger(precios)
    
    st.markdown("### Indicadores Técnicos Calculados")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precio", f"${precios.iloc[-1]:,.2f}")
    rsi_val = rsi.dropna().iloc[-1] if len(rsi.dropna()) > 0 else 0
    col2.metric("RSI (14)", f"{rsi_val:.2f}")
    macd_val = macd.dropna().iloc[-1] if len(macd.dropna()) > 0 else 0
    col3.metric("MACD", f"{macd_val:.4f}")
    col4.metric("Bollinger", f"${bb_up.iloc[-1]:,.2f}")
    
    if rsi_val > 70:
        st.info(f"RSI {rsi_val:.2f}: Zona de sobrecompra")
    elif rsi_val < 30:
        st.success(f"RSI {rsi_val:.2f}: Zona de sobreventa")
    else:
        st.info(f"RSI {rsi_val:.2f}: Zona neutral")
    
    st.session_state.modulos_completados.append("Analisis Tecnico")


def contenido_rendimientos():
    """Contenido del módulo Rendimientos."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    rend = calcular_rendimientos(datos, "log")
    
    st.markdown("### Estadísticas de Rendimientos")
    stats = []
    for t in datos.columns:
        r = rend[t].dropna()
        s = estadisticas_descriptivas(r)
        stats.append({
            "Activo": t,
            "Media":    f"{s['media']:.4%}",
            "Desv. Std":f"{s['volatilidad']:.4%}",
            "Sharpe":   f"{sharpe_ratio(r):.4f}",
        })
    st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)
    st.session_state.modulos_completados.append("Rendimientos")


def contenido_garch():
    """Contenido del módulo GARCH."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    activo = st.selectbox("Seleccionar Activo:", list(datos.columns), key="activo_garch")
    
    st.latex(r"\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2")
    
    if st.button("Estimar GARCH(1,1)", type="primary"):
        with st.spinner("Estimando modelo GARCH..."):
            rend = calcular_rendimientos(datos[activo], "log").dropna()
            res = estimar_garch(rend)
            if res:
                st.session_state[f'garch_{activo}'] = res
                st.success("Modelo estimado exitosamente")
    
    if f'garch_{activo}' in st.session_state:
        res = st.session_state[f'garch_{activo}']
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("w", f"{res['omega']:.6f}")
        col2.metric("a", f"{res['alpha']:.6f}")
        col3.metric("b", f"{res['beta']:.6f}")
        col4.metric("Persist.", f"{res['persistencia']:.4f}")
        st.session_state.modulos_completados.append("ARCH/GARCH")


def contenido_capm():
    """Contenido del módulo CAPM."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    if BENCHMARK not in datos.columns:
        st.error(f"{BENCHMARK} no encontrado"); return
    
    activo = st.selectbox("Seleccionar Activo:", [t for t in datos.columns if t != BENCHMARK], key="activo_capm")
    
    st.latex(r"E(R_i) = R_f + \beta(R_m - R_f)")
    
    with st.spinner("Calculando CAPM..."):
        ra = calcular_rendimientos(datos[activo]).dropna()
        rm = calcular_rendimientos(datos[BENCHMARK]).dropna()
        fc = ra.index.intersection(rm.index)
        res = calcular_capm(ra.loc[fc], rm.loc[fc])
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Beta",    f"{res['beta']:.4f}")
    col2.metric("Alpha",   f"{res['alpha_anual']:.4%}")
    col3.metric("R²",      f"{res['r2']:.4f}")
    col4.metric("p-valor", f"{res['p_value']:.4f}")
    st.session_state.modulos_completados.append("CAPM")


def contenido_var_cvar():
    """Contenido del módulo VaR y CVaR."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    activo = st.selectbox("Seleccionar Activo:", list(datos.columns), key="activo_var")
    conf = st.slider("Nivel de Confianza:", 0.90, 0.99, 0.95, 0.01)
    rend = calcular_rendimientos(datos[activo]).dropna()
    
    vp = var_parametrico(rend, conf)
    vh = var_historico(rend, conf)
    vm = var_montecarlo(rend, conf)
    
    st.markdown(f"### Value at Risk ({conf:.0%})")
    col1, col2, col3 = st.columns(3)
    col1.metric("VaR Param.", f"{vp['VaR']*100:.3f}%")
    col2.metric("VaR Hist.",  f"{vh['VaR']*100:.3f}%")
    col3.metric("VaR MC",     f"{vm['VaR']*100:.3f}%")
    st.session_state.modulos_completados.append("VaR y CVaR")


def contenido_markowitz():
    """Contenido del módulo Markowitz."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    
    if st.button("Optimizar Portafolio", type="primary"):
        with st.spinner("Optimizando portafolio..."):
            rend = calcular_rendimientos(datos, "log").dropna()
            res = optimizar_portafolio(rend)
            st.session_state['markowitz'] = res
            st.success("Optimización completada")
    
    if 'markowitz' in st.session_state:
        res = st.session_state['markowitz']
        mvp = res['mvp']
        col1, col2, col3 = st.columns(3)
        col1.metric("MVP Vol.", f"{mvp['Volatilidad']*100:.2f}%")
        col2.metric("MVP Ret.", f"{mvp['Retorno']*100:.2f}%")
        col3.metric("MVP Sharpe", f"{mvp['Sharpe']:.4f}")
        st.session_state.modulos_completados.append("Markowitz")


def contenido_senales():
    """Contenido del módulo Señales."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    activo = st.selectbox("Seleccionar Activo:", list(datos.columns), key="activo_senales")
    precios = datos[activo]
    
    with st.spinner("Calculando señales..."):
        rsi = calcular_rsi(precios)
        macd, macd_sig, _ = calcular_macd(precios)
    
    rsi_val = rsi.dropna().iloc[-1]
    macd_val = macd.dropna().iloc[-1]
    
    col1, col2 = st.columns(2)
    col1.metric("RSI", f"{rsi_val:.2f}")
    col2.metric("MACD", f"{macd_val:.4f}")
    
    if rsi_val > 70:
        st.info("SOBRECOMPRA - Señal de VENTA")
    elif rsi_val < 30:
        st.success("SOBREVENTA - Señal de COMPRA")
    else:
        st.info("NEUTRAL")
    st.session_state.modulos_completados.append("Senales")


def contenido_macro():
    """Contenido del módulo Macro."""
    if st.session_state.datos is None:
        st.warning("Primero carga datos en el módulo DATOS"); return
    
    datos = st.session_state.datos
    if BENCHMARK not in datos.columns:
        st.error("Benchmark no encontrado"); return
    
    st.markdown("### Rendimientos vs Benchmark")
    rend = calcular_rendimientos(datos, "log").dropna()
    tabla = []
    for t in datos.columns:
        r = rend[t]
        tabla.append({
            "Activo": t,
            "Retorno Anual": f"{rendimiento_anualizado(r):.2%}",
            "Volatilidad": f"{volatilidad_anualizada(r):.2%}",
            "Sharpe": f"{sharpe_ratio(r):.4f}",
        })
    st.dataframe(pd.DataFrame(tabla), use_container_width=True, hide_index=True)
    st.session_state.modulos_completados.append("Macro")


# ============================================================
# DIALOGO — se abre al hacer click en una esfera
# ============================================================

@st.dialog("RiskLab USTA", width="large")
def _abrir_modulo():
    mod = st.session_state.get("modulo_activo", "datos")
    titulo = MODULOS_MAP.get(mod, ("Modulo",))[0]
    fn_name = MODULOS_MAP.get(mod, (None, None))[1]
    st.markdown(
        f'<div style="font-size:1.1rem; font-weight:700; color:#1e293b; '
        f'border-left:4px solid #667eea; padding:4px 0 6px 12px; '
        f'margin-bottom:14px;">{titulo}</div>',
        unsafe_allow_html=True,
    )
    fns = {
        "contenido_datos":            contenido_datos,
        "contenido_analisis_tecnico": contenido_analisis_tecnico,
        "contenido_rendimientos":     contenido_rendimientos,
        "contenido_garch":            contenido_garch,
        "contenido_capm":             contenido_capm,
        "contenido_var_cvar":         contenido_var_cvar,
        "contenido_markowitz":        contenido_markowitz,
        "contenido_senales":          contenido_senales,
        "contenido_macro":            contenido_macro,
    }
    if fn_name in fns:
        fns[fn_name]()


# ============================================================
# DASHBOARD PRINCIPAL
# ============================================================

def mostrar_dashboard():
    """Dashboard: esferas como navegacion, modal para contenido."""

    # CSS tema oscuro (fondo de la pagina Streamlit)
    st.markdown(CSS_DISENO, unsafe_allow_html=True)

    # Session state
    for k, v in {
        "datos":               None,
        "info_activos":        {},
        "periodo_activo":      "2y",
        "modulo_activo":       "datos",
        "sphere_click":        None,
        "modulos_completados": [],
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v

    datos_ok    = st.session_state.datos is not None
    tickers_str = (", ".join(st.session_state.datos.columns.tolist())
                   if datos_ok else "")

    # Componente de esferas (bidireccional via declare_component)
    clicked = _esferas_component(
        datos_cargados=datos_ok,
        tickers_str=tickers_str,
        modulo_activo=st.session_state.sphere_click or "",
        key="spheres",
        default=None,
    )

    # Click nuevo → abrir modal del modulo
    if clicked is not None and clicked != st.session_state.sphere_click:
        st.session_state.sphere_click   = clicked
        st.session_state.modulo_activo  = clicked
        _abrir_modulo()

    # Nada mas debajo del diagrama
    st.markdown(
        '<div style="text-align:center; color:#a0aec0; '
        'font-size:0.80rem; margin-top:4px;">'
        'Haz clic en una esfera para abrir el modulo</div>',
        unsafe_allow_html=True,
    )
