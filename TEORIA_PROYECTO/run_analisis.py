# run_analisis.py — Ejecuta todos los módulos y muestra resultados en consola
import sys, os, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats as sp_stats

# ── Tickers de referencia ─────────────────────────────────────
TICKER   = "AAPL"
TICKERS  = ["AAPL", "TSLA", "NVDA"]
PERIODO  = "1y"

DIV = "=" * 60

def banner(titulo):
    print(f"\n{DIV}")
    print(f"  {titulo}")
    print(DIV)

def sub(titulo):
    print(f"\n  ── {titulo}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 1 — Análisis Técnico
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 1 — Análisis Técnico  |  Ticker: AAPL  |  Periodo: 1 año")

from modules.modulo_1_tecnico import descargar_ohlcv, calcular_indicadores, interpretar as m1_interp

df1 = descargar_ohlcv(TICKER, PERIODO)
df1 = calcular_indicadores(df1, ema_n=20)
ult  = df1.iloc[-1]
prev = df1.iloc[-2]

precio = float(ult["Close"])
ema    = float(ult["EMA20"])
rsi    = float(ult["RSI"])
macd_v = float(ult["MACD"])
sig_v  = float(ult["Signal"])
var_d  = (precio - float(prev["Close"])) / float(prev["Close"])

print(f"\n  Precio actual   : ${precio:,.2f}  ({var_d:+.2%} vs ayer)")
print(f"  EMA 20 días     : ${ema:,.2f}")
print(f"  RSI (14)        : {rsi:.1f}/100")
print(f"  MACD            : {macd_v:+.4f}  |  Señal: {sig_v:+.4f}")
print(f"  Vol. 20d anual  : {float(df1['Close'].pct_change().rolling(20).std().iloc[-1]) * (252**0.5):.1%}")

señales_m1 = m1_interp(df1, ema_n=20)
sub("Interpretación")
print(f"  Tendencia  : {señales_m1['tendencia'][0]}")
print(f"             : {señales_m1['tendencia'][1]}")
print(f"  Precio     : {señales_m1['rsi'][0]}")
print(f"             : {señales_m1['rsi'][1]}")
print(f"  Fuerza     : {señales_m1['macd'][0]}")
print(f"             : {señales_m1['macd'][1]}")
sub("Conclusión")
print(f"  {señales_m1['resumen']}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 2 — Rendimientos
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 2 — Rendimientos y Estadística  |  Ticker: AAPL  |  Periodo: 1 año")

from modules.modulo_2_rendimientos import (
    descargar_close, calcular_rendimientos, estadisticas,
    pruebas_normalidad, hechos_estilizados, interpretar as m2_interp
)

precios2 = descargar_close(TICKER, PERIODO)
r2       = calcular_rendimientos(precios2, "log")
s2       = estadisticas(r2)
n2       = pruebas_normalidad(r2)
h2       = hechos_estilizados(r2)

print(f"\n  Observaciones       : {s2['n']:,} días")
print(f"  Cambio promedio/día : {s2['media']:+.3%}")
print(f"  Riesgo diario (σ)   : {s2['std']:.3%}")
print(f"  Riesgo anual        : {s2['sigma_anual']:.1%}")
print(f"  Retorno anual est.  : {s2['mu_anual']:+.1%}")
print(f"  Sharpe ratio        : {s2['sharpe']:.2f}")
print(f"  Mejor día           : {s2['max']:+.2%}")
print(f"  Peor día            : {s2['min']:+.2%}")
print(f"  VaR 5%              : {s2['p5']:+.2%}")
print(f"  CVaR 5%             : {float(r2[r2 <= s2['p5']].mean()):+.2%}")

sub("Comportamiento estadístico")
print(f"  Distribución normal : {'Sí' if n2['jb_normal'] else 'No'} (JB p={n2['jb_p']:.4f})")
print(f"  Cambios extremos +frecuentes de lo normal: {'Sí' if h2['colas_pesadas'] else 'No'}")
print(f"  Rachas de riesgo    : {'Detectadas' if h2['clustering'] else 'No detectadas'}")
print(f"  Caídas + nerviosas  : {'Sí' if h2['apalancamiento'] else 'No'}")

sub("Interpretación")
msgs2 = m2_interp(s2, n2, h2)
for m in msgs2:
    print(f"  {m['titulo']}")
    print(f"    → {m['detalle']}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 3 — GARCH
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 3 — GARCH / Volatilidad  |  Ticker: AAPL  |  Periodo: 1 año")

from modules.modulo_3_garch import (
    descargar_rendimientos, ajustar_modelos, tabla_comparacion,
    mejor_modelo, diagnosticar, pronosticar, interpretar as m3_interp
)

r3       = descargar_rendimientos(TICKER, PERIODO)
res3     = ajustar_modelos(r3)
mejor3   = mejor_modelo(res3)
res_mej3 = res3[mejor3]
diag3    = diagnosticar(res_mej3)
fc3      = pronosticar(res_mej3, 10)

vol_act3 = float(res_mej3.conditional_volatility.iloc[-1])
vol_med3 = float(res_mej3.conditional_volatility.mean())
vol_max3 = float(res_mej3.conditional_volatility.max())
nivel3   = "ALTO" if vol_act3 > vol_med3 * 1.1 else ("BAJO" if vol_act3 < vol_med3 * 0.9 else "NORMAL")

print(f"\n  Mejor modelo        : {mejor3}")
print(f"  AIC                 : {res_mej3.aic:,.2f}")
print(f"  Riesgo actual       : {vol_act3:.4f}%  → Nivel: {nivel3}")
print(f"  Riesgo promedio     : {vol_med3:.4f}%")
print(f"  Riesgo máximo hist. : {vol_max3:.4f}%")
print(f"  Pronóstico 10 días  : {fc3['Vol. (%)'].mean():.4f}%  (media)")
print(f"  Residuos normales   : {'Sí' if diag3['normal'] else 'No'} (JB p={diag3['jb_p']:.4f})")

sub("Tabla AIC / BIC")
tabla3 = tabla_comparacion(res3)
for _, row in tabla3.iterrows():
    print(f"  {row['Modelo']:15} | AIC: {row['AIC']:>12} | BIC: {row['BIC']:>12}")

sub("Interpretación")
msgs3 = m3_interp(res3, mejor3, diag3, fc3, r3)
for m in msgs3:
    print(f"  {m['titulo']}")
    print(f"    → {m['detalle']}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 4 — CAPM / Beta
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 4 — CAPM y Beta  |  Tickers: AAPL, TSLA, NVDA  |  Benchmark: S&P 500")

from modules.modulo_4_capm import (
    descargar_serie, rendimientos_log, calcular_beta,
    capm, clasificar_beta, obtener_tasa_libre_riesgo, interpretar as m4_interp
)

rf4    = obtener_tasa_libre_riesgo()
p_sp   = descargar_serie("^GSPC", "2y")
rm4    = rendimientos_log(p_sp)

print(f"\n  Tasa libre de riesgo (^IRX) : {rf4:.3%} anual")
print(f"  Benchmark usado             : S&P 500 (^GSPC)")
print()

for tk in TICKERS:
    p_tk  = descargar_serie(tk, "2y")
    if p_tk is None:
        print(f"  {tk}: sin datos")
        continue
    ri4   = rendimientos_log(p_tk)
    bres4 = calcular_beta(ri4, rm4)
    cres4 = capm(bres4["beta"], rm4, rf4)
    cl4, _ = clasificar_beta(bres4["beta"])
    print(f"  {tk:6} | Beta: {bres4['beta']:+.3f} ({cl4:15}) | "
          f"Ret. esperado: {cres4['ret_esperado']:+.1%}/año | "
          f"Alpha: {bres4['alpha_anual']:+.1%}/año | R²: {bres4['r2']:.3f}")

sub("Interpretación — AAPL")
p_aapl = descargar_serie("AAPL", "2y")
ri_aapl = rendimientos_log(p_aapl)
bres_aapl = calcular_beta(ri_aapl, rm4)
cres_aapl = capm(bres_aapl["beta"], rm4, rf4)
br_aapl   = pd.Series(dtype=float)
msgs4 = m4_interp("AAPL", bres_aapl, cres_aapl, br_aapl)
for m in msgs4:
    print(f"  {m['titulo']}")
    print(f"    → {m['detalle']}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 5 — VaR / CVaR
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 5 — VaR y CVaR  |  Ticker: AAPL  |  Periodo: 1 año")

from modules.modulo_5_var import (
    descargar_close as m5_dl, rendimientos_log as m5_rl,
    var_parametrico, var_historico, var_montecarlo,
    backtesting_kupiec, interpretar as m5_interp
)

precios5 = m5_dl(TICKER, PERIODO)
r5       = m5_rl(precios5)
vp5      = var_parametrico(r5, 0.95)
vh5      = var_historico(r5,   0.95)
vm5      = var_montecarlo(r5,  0.95, 50_000)
kup5     = backtesting_kupiec(r5, vp5["VaR_d"], 0.95)

print(f"\n  Nivel de confianza      : 95%")
print(f"\n  VaR Paramétrico diario  : {vp5['VaR_d']:.3%}")
print(f"  VaR Histórico diario    : {vh5['VaR_d']:.3%}")
print(f"  VaR Monte Carlo diario  : {vm5['VaR_d']:.3%}")
print(f"\n  CVaR Paramétrico diario : {vp5['CVaR_d']:.3%}")
print(f"\n  VaR Anual (param.)      : {vp5['VaR_a']:.2%}")
print(f"  CVaR Anual (param.)     : {vp5['CVaR_a']:.2%}")

sub("Backtesting Kupiec")
print(f"  Observaciones           : {kup5['T']:,}")
print(f"  Violaciones observadas  : {kup5['violaciones']}")
print(f"  Violaciones esperadas   : {kup5.get('p_esperadas', 0):.1f}")
if not np.isnan(kup5.get("p_value", np.nan)):
    estado_kup = 'VÁLIDO ✓' if not kup5['rechaza'] else 'INVÁLIDO ✗'
    print(f"  Kupiec p-value          : {kup5['p_value']:.4f}  → {estado_kup}")

sub("Interpretación")
msgs5 = m5_interp(r5, vp5, vh5, vm5, kup5, 0.95)
for m in msgs5:
    print(f"  {m['titulo']}")
    print(f"    → {m['detalle']}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 6 — Portafolio Markowitz
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 6 — Portafolio Markowitz  |  AAPL, TSLA, NVDA  |  Periodo: 2 años")

from modules.modulo_6_markowitz import (
    descargar_multi, rendimientos_log as m6_rl,
    obtener_rf, simular_portafolios, optimizar, interpretar as m6_interp
)

precios6 = descargar_multi(TICKERS, "2y")
rend6    = m6_rl(precios6)
rf6      = obtener_rf()
sim6     = simular_portafolios(rend6, rf6, n_sims=10_000)
opt6     = optimizar(sim6)
mvp6     = opt6["mvp"]
ms6      = opt6["maxsr"]
tks6     = list(precios6.columns)

print(f"\n  Activos              : {', '.join(tks6)}")
print(f"  Tasa libre de riesgo : {rf6:.3%}")
print(f"  Simulaciones         : 10,000 portafolios")

sub("Portafolio Recomendado (Máximo Sharpe)")
print(f"  Retorno esperado/año : {ms6['retorno']:+.1%}")
print(f"  Riesgo anual         : {ms6['vol']:.1%}")
print(f"  Sharpe ratio         : {ms6['sharpe']:.3f}")
print(f"  Distribución:")
for tk, w in zip(tks6, ms6["pesos"]):
    bar = "█" * int(w * 40)
    print(f"    {tk:6} : {w:.1%}  {bar}")

sub("Portafolio Conservador (Mínima Varianza)")
print(f"  Retorno esperado/año : {mvp6['retorno']:+.1%}")
print(f"  Riesgo anual         : {mvp6['vol']:.1%}")
print(f"  Sharpe ratio         : {mvp6['sharpe']:.3f}")
print(f"  Distribución:")
for tk, w in zip(tks6, mvp6["pesos"]):
    bar = "█" * int(w * 40)
    print(f"    {tk:6} : {w:.1%}  {bar}")

sub("Correlación entre activos")
corr6 = rend6.corr()
for i, tk1 in enumerate(tks6):
    for j, tk2 in enumerate(tks6):
        if j > i:
            print(f"  {tk1} ↔ {tk2} : {corr6.loc[tk1, tk2]:.3f}")

sub("Interpretación")
msgs6 = m6_interp(sim6, opt6, rend6)
for m in msgs6:
    print(f"  {m['titulo']}")
    print(f"    → {m['detalle']}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 7 — Señales de Trading
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 7 — Señales de Trading  |  AAPL, TSLA, NVDA  |  Periodo: 1 año")

from modules.modulo_7_senales import (
    descargar_ohlcv as m7_dl, calcular_indicadores as m7_calc,
    señales_actuales, decision_final, interpretar as m7_interp,
    COMPRA, VENTA, NEUTRAL, _LABELS, _COLORES
)

for tk in TICKERS:
    df7 = m7_dl(tk, "1y")
    if df7 is None:
        print(f"  {tk}: sin datos")
        continue
    df7  = m7_calc(df7)
    sñ7  = señales_actuales(df7)
    dec7, n_c7, n_v7, n_n7, punt7 = decision_final(sñ7)

    lbl7 = _LABELS[dec7]
    print(f"\n  ┌─ {tk} {'─'*(30-len(tk))}┐")
    print(f"  │  Decisión : {lbl7}  (score {punt7:+}/5)")
    print(f"  │  Compras: {n_c7}  Ventas: {n_v7}  Neutral: {n_n7}")
    print(f"  │")
    for ind, (val, detalle) in sñ7.items():
        ico = "✔" if val == COMPRA else ("✘" if val == VENTA else "•")
        print(f"  │  {ico} {ind:12} : {_LABELS[val]}  — {detalle}")
    print(f"  └{'─'*34}┘")
    sub(f"Interpretación {tk}")
    texto7 = m7_interp(tk, dec7, sñ7, n_c7, n_v7, n_n7, puntaje=punt7)
    for linea in texto7.split("  \n"):
        if linea.strip():
            print(f"  {linea.strip()}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 8 — Macro y Benchmark
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 8 — Macro y Benchmark  |  AAPL, TSLA, NVDA vs S&P 500")

def _dl_close_simple(ticker, period="1y"):
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df.empty: return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel("Ticker")
        return df["Close"].squeeze().dropna()
    except:
        return None

# Indicadores macro
macro_tickers = {
    "VIX (Miedo)"       : "^VIX",
    "Oro"               : "GC=F",
    "Petróleo WTI"      : "CL=F",
    "USD/EUR"           : "EURUSD=X",
    "T-Bill 13s (%)"    : "^IRX",
}

print()
for nombre, tk_m in macro_tickers.items():
    s = _dl_close_simple(tk_m, "5d")
    if s is not None and not s.empty:
        val  = float(s.iloc[-1])
        prev = float(s.iloc[-2]) if len(s) > 1 else val
        chg  = (val - prev) / prev if prev != 0 else 0
        print(f"  {nombre:22}: {val:>10.2f}  ({chg:+.2%} últimos días)")

sub("Portafolio EW vs S&P 500 (1 año)")
sp500 = _dl_close_simple("^GSPC", "1y")
pf_data = {}
for tk in TICKERS:
    s = _dl_close_simple(tk, "1y")
    if s is not None:
        pf_data[tk] = s

if pf_data and sp500 is not None:
    df_pf = pd.DataFrame(pf_data).dropna()
    sp_al = sp500.reindex(df_pf.index).dropna()
    df_pf = df_pf.reindex(sp_al.index)

    ret_pf_ind = np.log(df_pf / df_pf.shift(1)).dropna()
    ret_ew     = ret_pf_ind.mean(axis=1)
    ret_sp     = np.log(sp_al / sp_al.shift(1)).dropna()

    # Alinear
    idx_com = ret_ew.index.intersection(ret_sp.index)
    ret_ew  = ret_ew.loc[idx_com]
    ret_sp  = ret_sp.loc[idx_com]

    ret_ew_a  = float(ret_ew.mean()) * 252
    vol_ew_a  = float(ret_ew.std()) * (252**0.5)
    ret_sp_a  = float(ret_sp.mean()) * 252
    vol_sp_a  = float(ret_sp.std()) * (252**0.5)
    sharpe_ew = ret_ew_a / vol_ew_a if vol_ew_a > 0 else np.nan
    sharpe_sp = ret_sp_a / vol_sp_a if vol_sp_a > 0 else np.nan

    # Max drawdown portafolio
    cum_ew = (1 + ret_ew).cumprod()
    dd_ew  = float(((cum_ew - cum_ew.cummax()) / cum_ew.cummax()).min())
    cum_sp = (1 + ret_sp).cumprod()
    dd_sp  = float(((cum_sp - cum_sp.cummax()) / cum_sp.cummax()).min())

    print(f"  {'':25}  {'Portafolio EW':>15}  {'S&P 500':>10}")
    print(f"  {'Retorno anual est.':25}: {ret_ew_a:>+14.1%}  {ret_sp_a:>+9.1%}")
    print(f"  {'Riesgo anual':25}: {vol_ew_a:>14.1%}  {vol_sp_a:>9.1%}")
    print(f"  {'Sharpe ratio':25}: {sharpe_ew:>14.2f}  {sharpe_sp:>9.2f}")
    print(f"  {'Max. Drawdown':25}: {dd_ew:>14.1%}  {dd_sp:>9.1%}")

# ─────────────────────────────────────────────────────────────
# MÓDULO 9 — Comparación y Ranking
# ─────────────────────────────────────────────────────────────
banner("MÓDULO 9 — Comparación y Ranking Final  |  AAPL, TSLA, NVDA")

resultados_comp = []
for tk in TICKERS:
    s9 = _dl_close_simple(tk, "2y")
    if s9 is None: continue
    r9 = np.log(s9 / s9.shift(1)).dropna()

    mu9   = float(r9.mean()) * 252
    sig9  = float(r9.std()) * (252**0.5)
    shar9 = mu9 / sig9 if sig9 > 0 else np.nan

    # VaR histórico 95%
    var9  = float(-np.percentile(r9, 5))
    # CVaR
    cvar9 = float(-r9[r9 <= -var9].mean()) if (r9 <= -var9).any() else var9

    # Beta vs S&P
    sp9 = _dl_close_simple("^GSPC", "2y")
    r_sp9 = np.log(sp9 / sp9.shift(1)).dropna()
    idx9  = r9.index.intersection(r_sp9.index)
    ri9_a = r9.loc[idx9].values
    rm9_a = r_sp9.loc[idx9].values
    cov9  = np.cov(ri9_a, rm9_a, ddof=1)
    beta9 = cov9[0,1] / cov9[1,1] if cov9[1,1] != 0 else np.nan

    # Max drawdown
    cum9  = (1 + r9).cumprod()
    mdd9  = float(((cum9 - cum9.cummax()) / cum9.cummax()).min())

    resultados_comp.append({
        "Ticker"        : tk,
        "Retorno/año"   : mu9,
        "Riesgo/año"    : sig9,
        "Sharpe"        : shar9,
        "VaR 95% (d)"  : var9,
        "CVaR 95% (d)" : cvar9,
        "Beta"          : beta9,
        "Max Drawdown"  : mdd9,
    })

df_comp = pd.DataFrame(resultados_comp).set_index("Ticker")

print(f"\n  {'Métrica':22} ", end="")
for tk in df_comp.index:
    print(f"  {tk:>10}", end="")
print()
print(f"  {'-'*22} ", end="")
for _ in df_comp.index:
    print(f"  {'─'*10}", end="")
print()

filas = [
    ("Retorno anual",     "Retorno/año",  "{:+.1%}"),
    ("Riesgo anual",      "Riesgo/año",   "{:.1%}"),
    ("Sharpe ratio",      "Sharpe",       "{:.3f}"),
    ("VaR 95% diario",    "VaR 95% (d)", "{:.2%}"),
    ("CVaR 95% diario",   "CVaR 95% (d)","{:.2%}"),
    ("Beta (vs S&P500)",  "Beta",         "{:.3f}"),
    ("Max. Drawdown",     "Max Drawdown", "{:.1%}"),
]
for label, col, fmt in filas:
    print(f"  {label:22} ", end="")
    for tk in df_comp.index:
        val = df_comp.loc[tk, col]
        print(f"  {fmt.format(val):>10}", end="")
    print()

# Ranking por Sharpe
print()
sub("Ranking por Sharpe (mejor relación retorno/riesgo)")
ranking = df_comp["Sharpe"].sort_values(ascending=False)
for i, (tk, sh) in enumerate(ranking.items(), 1):
    ret  = df_comp.loc[tk, "Retorno/año"]
    rsg  = df_comp.loc[tk, "Riesgo/año"]
    medal = ["🥇","🥈","🥉"][i-1] if i <= 3 else f"#{i}"
    print(f"  {medal}  {tk:6}  Sharpe {sh:.3f}  | Retorno {ret:+.1%}/año  | Riesgo {rsg:.1%}/año")

print(f"\n{DIV}")
print("  ANÁLISIS COMPLETADO")
print(DIV)
