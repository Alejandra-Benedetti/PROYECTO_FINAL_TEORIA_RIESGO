# =============================================================
# utils/reporte.py
# RiskLab USTA — Generador de Reportes HTML y Excel
# =============================================================
# HTML: gráficos Plotly interactivos embebidos + tablas + interpretaciones
# Excel: datos, métricas e interpretaciones en hojas separadas
# =============================================================

import io
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go


# ─────────────────────────────────────────────────────────────────
# CSS DARK THEME
# ─────────────────────────────────────────────────────────────────

_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    background: #0f1428;
    color: #e0e0e0;
    font-family: 'Segoe UI', Arial, sans-serif;
    line-height: 1.6;
}
.container {
    max-width: 1200px;
    margin: 0 auto;
    padding: 32px 24px;
}
header {
    border-bottom: 2px solid #667eea;
    padding-bottom: 20px;
    margin-bottom: 32px;
}
.brand {
    font-size: 0.78rem;
    color: #667eea;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
h1 { font-size: 1.75rem; font-weight: 700; color: #ffffff; margin-bottom: 6px; }
.meta { font-size: 0.85rem; color: #9ca3af; }
.meta strong { color: #e0e0e0; }

/* Métricas */
.metricas {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    gap: 14px;
    margin: 28px 0;
}
.metrica-card {
    background: rgba(30, 40, 80, 0.7);
    border: 1px solid rgba(102, 126, 234, 0.3);
    border-radius: 12px;
    padding: 16px 14px;
    text-align: center;
}
.metrica-label {
    font-size: 0.72rem;
    color: #9ca3af;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.metrica-valor {
    font-size: 1.45rem;
    font-weight: 700;
    color: #ffffff;
}
.metrica-delta { font-size: 0.85rem; margin-top: 4px; }
.delta-pos { color: #26a69a; }
.delta-neg { color: #ef5350; }
.delta-neu { color: #9ca3af; }

/* Sección */
h2 {
    font-size: 1.15rem;
    font-weight: 600;
    color: #e0e0e0;
    margin: 36px 0 12px;
    padding-left: 12px;
    border-left: 4px solid #667eea;
}
h3 {
    font-size: 0.92rem;
    font-weight: 600;
    color: #b0b7c3;
    margin: 20px 0 4px;
}
.caption {
    font-size: 0.8rem;
    color: #6b7280;
    margin-bottom: 10px;
    font-style: italic;
}
.chart-box {
    background: rgba(15, 20, 40, 0.9);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 20px;
    overflow: hidden;
}

/* Interpretaciones */
.interp-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 12px;
    margin-top: 12px;
}
.interp-card {
    border-radius: 10px;
    padding: 14px 16px;
    border: 1px solid transparent;
}
.interp-success { background: rgba(6,78,59,0.55); border-color: rgba(38,166,154,0.4); }
.interp-error   { background: rgba(127,29,29,0.55); border-color: rgba(239,83,80,0.4); }
.interp-warning { background: rgba(78,50,0,0.55); border-color: rgba(255,152,0,0.4); }
.interp-info    { background: rgba(30,58,138,0.55); border-color: rgba(102,126,234,0.4); }
.interp-titulo  { font-size: 0.88rem; font-weight: 700; color: #f3f4f6; margin-bottom: 6px; }
.interp-detalle { font-size: 0.8rem; color: #d1d5db; line-height: 1.55; }

/* Conclusión */
.conclusion {
    background: rgba(102,126,234,0.15);
    border: 1px solid rgba(102,126,234,0.4);
    border-radius: 12px;
    padding: 18px 20px;
    margin-top: 16px;
    font-size: 0.88rem;
    color: #e0e0e0;
    line-height: 1.6;
    white-space: pre-line;
}

/* Tablas */
.tabla-titulo { font-size: 0.88rem; color: #9ca3af; margin: 24px 0 8px; }
.tabla-wrap { overflow-x: auto; margin-bottom: 24px; }
table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
th {
    background: rgba(102,126,234,0.2);
    color: #e0e0e0;
    padding: 9px 14px;
    text-align: left;
    font-weight: 600;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}
td {
    padding: 7px 14px;
    color: #d1d5db;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}
tr:last-child td { border-bottom: none; }
tr:hover td { background: rgba(102,126,234,0.06); }

/* Footer */
footer {
    border-top: 1px solid rgba(255,255,255,0.08);
    padding-top: 20px;
    margin-top: 48px;
    text-align: center;
    font-size: 0.75rem;
    color: #6b7280;
}
"""


# ─────────────────────────────────────────────────────────────────
# HELPERS INTERNOS
# ─────────────────────────────────────────────────────────────────

def _metrica_html(label: str, valor: str,
                  delta: str = "", delta_tipo: str = "neu") -> str:
    cls = {"pos": "delta-pos", "neg": "delta-neg", "neu": "delta-neu"}.get(delta_tipo, "delta-neu")
    delta_div = f'<div class="metrica-delta {cls}">{delta}</div>' if delta else ""
    return (
        f'<div class="metrica-card">'
        f'<div class="metrica-label">{label}</div>'
        f'<div class="metrica-valor">{valor}</div>'
        f'{delta_div}</div>'
    )


def _interp_html(titulo: str, detalle: str, tipo: str) -> str:
    cls = {
        "success": "interp-success",
        "error":   "interp-error",
        "warning": "interp-warning",
        "info":    "interp-info",
    }.get(tipo, "interp-info")
    return (
        f'<div class="interp-card {cls}">'
        f'<div class="interp-titulo">{titulo}</div>'
        f'<div class="interp-detalle">{detalle}</div>'
        f'</div>'
    )


def _fig_to_html(fig: go.Figure, include_js: bool = False) -> str:
    """Convierte figura Plotly a bloque HTML (sin estructura completa)."""
    return fig.to_html(
        full_html=False,
        include_plotlyjs="cdn" if include_js else False,
        config={"responsive": True, "scrollZoom": True},
    )


# ─────────────────────────────────────────────────────────────────
# GENERADOR HTML
# ─────────────────────────────────────────────────────────────────

def generar_html(
    modulo: str,
    ticker: str,
    periodo: str,
    metricas: list,
    secciones: list,
    interpretaciones: list,
    tablas: list | None = None,
    resumen: str = "",
) -> str:
    """
    Genera un reporte HTML completo con gráficos interactivos.

    Args:
        modulo:           Nombre del módulo, p.ej. "Módulo 1 — Análisis Técnico"
        ticker:           Símbolo del activo, p.ej. "AAPL"
        periodo:          Periodo analizado, p.ej. "1 año"
        metricas:         Lista de dicts con keys: label, valor, delta (opt), delta_tipo (opt: pos/neg/neu)
        secciones:        Lista de dicts con keys: titulo (opt), caption (opt), fig (go.Figure)
        interpretaciones: Lista de dicts con keys: titulo, detalle, tipo (success/error/warning/info)
        tablas:           Lista de dicts con keys: titulo (opt), df (pd.DataFrame)
        resumen:          Texto de conclusión final (plain text)

    Returns:
        str: HTML completo listo para guardar/descargar.
    """
    fecha = datetime.now().strftime("%d/%m/%Y %H:%M")

    # ── Encabezado ───────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RiskLab USTA — {modulo} — {ticker}</title>
  <style>{_CSS}</style>
</head>
<body>
<div class="container">

<header>
  <div class="brand">RiskLab USTA &nbsp;·&nbsp; Análisis Financiero Cuantitativo</div>
  <h1>{modulo}</h1>
  <p class="meta">
    Activo: <strong>{ticker}</strong> &nbsp;|&nbsp;
    Periodo: <strong>{periodo}</strong> &nbsp;|&nbsp;
    Generado el {fecha}
  </p>
</header>
"""

    # ── Métricas ─────────────────────────────────────────────────
    if metricas:
        html += '\n<h2>Métricas Clave</h2>\n<div class="metricas">\n'
        for m in metricas:
            html += _metrica_html(
                m.get("label", ""),
                m.get("valor", "—"),
                m.get("delta", ""),
                m.get("delta_tipo", "neu"),
            ) + "\n"
        html += "</div>\n"

    # ── Gráficos ─────────────────────────────────────────────────
    if secciones:
        html += "\n<h2>Análisis Gráfico</h2>\n"
        first = True
        for s in secciones:
            fig     = s.get("fig")
            titulo  = s.get("titulo", "")
            caption = s.get("caption", "")
            if titulo:
                html += f'<h3>{titulo}</h3>\n'
            if caption:
                html += f'<p class="caption">{caption}</p>\n'
            if fig is not None:
                html += f'<div class="chart-box">{_fig_to_html(fig, include_js=first)}</div>\n'
                first = False

    # ── Interpretaciones ─────────────────────────────────────────
    if interpretaciones:
        html += '\n<h2>¿Qué nos dicen los datos?</h2>\n<div class="interp-grid">\n'
        for item in interpretaciones:
            if isinstance(item, dict):
                html += _interp_html(
                    item.get("titulo", ""),
                    item.get("detalle", ""),
                    item.get("tipo", "info"),
                ) + "\n"
        html += "</div>\n"

    # ── Conclusión ────────────────────────────────────────────────
    if resumen:
        html += f'\n<h2>Conclusión</h2>\n<div class="conclusion">{resumen}</div>\n'

    # ── Tablas ────────────────────────────────────────────────────
    if tablas:
        html += "\n<h2>Datos</h2>\n"
        for t in tablas:
            titulo = t.get("titulo", "")
            df_t   = t.get("df")
            if titulo:
                html += f'<p class="tabla-titulo">{titulo}</p>\n'
            if df_t is not None and not df_t.empty:
                html += '<div class="tabla-wrap">\n'
                html += df_t.to_html(index=False, border=0, escape=True) + "\n"
                html += "</div>\n"

    # ── Footer ────────────────────────────────────────────────────
    html += f"""
<footer>
  Generado por RiskLab USTA &nbsp;|&nbsp; {fecha}
  &nbsp;|&nbsp; Solo con fines educativos — no constituye asesoría financiera.
</footer>

</div>
</body>
</html>"""

    return html


# ─────────────────────────────────────────────────────────────────
# GENERADOR EXCEL
# ─────────────────────────────────────────────────────────────────

def generar_excel(
    modulo: str,
    ticker: str,
    metricas: list,
    tablas: list,
    interpretaciones: list,
) -> bytes:
    """
    Genera un archivo Excel con métricas, datos e interpretaciones.

    Args:
        modulo:           Nombre del módulo
        ticker:           Símbolo del activo
        metricas:         Lista de dicts con keys: label, valor
        tablas:           Lista de dicts con keys: titulo, df
        interpretaciones: Lista de dicts con keys: titulo, detalle, tipo

    Returns:
        bytes: contenido del archivo .xlsx
    """
    buf = io.BytesIO()

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # ── Hoja Info ─────────────────────────────────────────
        pd.DataFrame([
            {"Campo": "Módulo",    "Valor": modulo},
            {"Campo": "Ticker",    "Valor": ticker},
            {"Campo": "Generado",  "Valor": datetime.now().strftime("%d/%m/%Y %H:%M")},
            {"Campo": "Fuente",    "Valor": "Yahoo Finance (yfinance)"},
            {"Campo": "Nota",      "Valor": "Solo fines educativos. No es asesoría financiera."},
        ]).to_excel(writer, sheet_name="Info", index=False)

        # ── Hoja Métricas ─────────────────────────────────────
        if metricas:
            pd.DataFrame([
                {"Indicador": m.get("label", ""), "Valor": m.get("valor", ""),
                 "Variación": m.get("delta", "")}
                for m in metricas
            ]).to_excel(writer, sheet_name="Métricas", index=False)

        # ── Hojas de datos ────────────────────────────────────
        for t in (tablas or []):
            df_t   = t.get("df")
            titulo = (t.get("titulo") or "Datos")[:31]  # Excel: max 31 chars
            if df_t is not None and not df_t.empty:
                df_t.to_excel(writer, sheet_name=titulo, index=False)

        # ── Hoja Interpretaciones ─────────────────────────────
        if interpretaciones:
            pd.DataFrame([
                {"Señal":   i.get("titulo", ""),
                 "Detalle": i.get("detalle", ""),
                 "Tipo":    i.get("tipo", "")}
                for i in interpretaciones
                if isinstance(i, dict)
            ]).to_excel(writer, sheet_name="Interpretaciones", index=False)

    buf.seek(0)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────
# HELPER STREAMLIT — botones de descarga en 2 columnas
# ─────────────────────────────────────────────────────────────────

def seccion_descarga(
    html_content: str,
    excel_bytes: bytes,
    ticker: str,
    modulo_short: str,
    per_ticker: dict | None = None,
) -> None:
    """
    Renderiza los botones de descarga (HTML y Excel) en Streamlit.
    Si se pasa per_ticker, muestra un selector para elegir activo o todos.

    Args:
        html_content:  HTML para "Todos los activos"
        excel_bytes:   Excel para "Todos los activos"
        ticker:        Etiqueta de ticker(s) para el nombre de archivo
        modulo_short:  Nombre corto del módulo, p.ej. "M1_Tecnico"
        per_ticker:    Dict opcional {"AAPL": {"html": str, "excel": bytes}, ...}
                       Permite descargar el reporte de un activo específico.
    """
    import streamlit as st
    st.markdown("---")
    st.markdown("#### Descargar Reporte")

    # ── Selector de activo (solo si hay más de un ticker) ──────
    if per_ticker and len(per_ticker) > 0:
        opciones_labels = [f"📊 Todos los activos ({ticker})"] + \
                          [f"🔍 Solo: {tk}" for tk in per_ticker]
        sel = st.selectbox(
            "¿Qué quieres descargar?",
            options=opciones_labels,
            key=f"dl_scope_{modulo_short}_{ticker[:20]}",
            help="Elige si quieres el reporte combinado o el de un activo específico.",
        )
        if sel == opciones_labels[0]:
            html_dl   = html_content
            excel_dl  = excel_bytes
            fname     = ticker
        else:
            tk_sel    = sel.replace("🔍 Solo: ", "")
            html_dl   = per_ticker[tk_sel]["html"]
            excel_dl  = per_ticker[tk_sel]["excel"]
            fname     = tk_sel
    else:
        html_dl  = html_content
        excel_dl = excel_bytes
        fname    = ticker

    # ── Botones de descarga ────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="⬇ HTML — Con gráficos interactivos",
            data=html_dl.encode("utf-8"),
            file_name=f"RiskLab_{modulo_short}_{fname}.html",
            mime="text/html",
            use_container_width=True,
            help="Abre en cualquier navegador. Incluye gráficos interactivos, datos e interpretaciones.",
        )
    with col2:
        st.download_button(
            label="⬇ Excel — Datos y métricas",
            data=excel_dl,
            file_name=f"RiskLab_{modulo_short}_{fname}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            help="Archivo Excel con métricas, datos tabulares e interpretaciones en hojas separadas.",
        )
