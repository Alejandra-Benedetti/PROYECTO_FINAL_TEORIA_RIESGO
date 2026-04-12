# -*- coding: utf-8 -*-
"""
Test completo del pipeline RiskLabUSTA
Ejecutar: python _test_pipeline.py
"""
import warnings
warnings.filterwarnings("ignore")
import sys
sys.stdout.reconfigure(encoding='utf-8')

import yfinance as yf
import pandas as pd
import numpy as np

# ── Configuración del test ────────────────────────────────────
TICKERS   = ['AAPL', 'MSFT', 'NVDA', 'GOOGL', 'META']
BENCHMARK = '^GSPC'
FI, FF    = '2020-01-01', '2024-12-31'

print("=" * 55)
print("  RISKLAB USTA — TEST COMPLETO PIPELINE")
print(f"  Portafolio : {' · '.join(TICKERS)}")
print(f"  Período    : {FI}  →  {FF}")
print("=" * 55)

# ── Descarga ──────────────────────────────────────────────────
print("\n[0] Descargando datos de Yahoo Finance...")
datos = yf.download(TICKERS + [BENCHMARK], start=FI, end=FF,
                    auto_adjust=True, progress=False)
close = datos['Close'].dropna(axis=1, how='all')

# Filtrar solo los tickers que se descargaron correctamente
tickers_ok = [t for t in TICKERS if t in close.columns]
print(f"    OK — {len(close)} días hábiles | disponibles: {tickers_ok}")
if len(tickers_ok) < 2:
    print("    ERROR: No hay suficientes activos. Abortando.")
    sys.exit(1)

# ── M1: Técnico ───────────────────────────────────────────────
print("\n[M1] Indicadores Técnicos")
try:
    from modules.modulo_1_tecnico import calcular_indicadores_tecnicos
    t1 = tickers_ok[0]
    res1 = calcular_indicadores_tecnicos(close[[t1]], t1)
    ultima = res1.tail(1)
    for col in ['SMA_20', 'EMA_12', 'RSI', 'MACD', 'BB_upper', 'BB_lower']:
        if col in ultima.columns:
            print(f"    {t1} {col:12s} = {float(ultima[col].iloc[0]):.4f}")
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

# ── M2: Rendimientos ──────────────────────────────────────────
print("\n[M2] Rendimientos Anualizados")
try:
    from modules.modulo_2_rendimientos import calcular_rendimientos, estadisticas_descriptivas
    ret   = calcular_rendimientos(close[tickers_ok])
    stats = estadisticas_descriptivas(ret['logaritmicos'])
    cols  = stats.columns.tolist()
    col_mu   = next(c for c in cols if 'anualiz' in c.lower() and 'media' in c.lower())
    col_vol  = next(c for c in cols if 'anualiz' in c.lower() and 'vol' in c.lower())
    col_asim = next(c for c in cols if 'asim' in c.lower())
    col_kurt = next(c for c in cols if 'excess' in c.lower() or 'exceso' in c.lower() or ('kurt' in c.lower() and 'exceso' in c.lower()) or c == cols[7])
    for t in tickers_ok:
        if t in stats.index:
            r = stats.loc[t]
            print(f"    {t:6s}  mu={float(r[col_mu])*100:+6.2f}%/an  "
                  f"vol={float(r[col_vol])*100:5.2f}%/an  "
                  f"asim={float(r[col_asim]):+.2f}  "
                  f"kurt={float(r[col_kurt]):.2f}")
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

# ── M3: GARCH ─────────────────────────────────────────────────
print(f"\n[M3] GARCH — {tickers_ok[0]} (modelo ganador)")
try:
    from modules.modulo_3_garch import estimar_garch
    t3   = tickers_ok[0]
    res3 = estimar_garch(close[[t3]], t3)
    mejor = res3['mejor_modelo']
    mod   = res3['modelos'][mejor]
    print(f"    Mejor modelo : {mejor}")
    print(f"    AIC={mod['AIC']:.2f}  BIC={mod['BIC']:.2f}  LogLik={mod['log_lik']:.2f}")
    pron = res3['pronostico']
    print(f"    Vol. pron. D+1: {float(pron['Vol. anualizada'].iloc[0])*100:.2f}%/an")
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

# ── M4: CAPM ──────────────────────────────────────────────────
print("\n[M4] CAPM y Beta")
try:
    from modules.modulo_4_capm import calcular_capm
    res4 = calcular_capm(close, tickers_ok, ticker_mercado=BENCHMARK)
    t4   = res4['tabla_resumen']
    for t in tickers_ok:
        if t in t4.index:
            row = t4.loc[t]
            alpha = float(row['Alpha (Jensen)'])
            beta  = float(row['Beta'])
            r2_col = [c for c in t4.columns if 'r' in c.lower() and ('2' in c or '\u00b2' in c)][0]
            r2    = float(row[r2_col])
            print(f"    {t:6s}  beta={beta:.3f}  alpha/an={alpha*100:+.2f}%  R2={r2:.3f}")
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

# ── M5: VaR ───────────────────────────────────────────────────
print("\n[M5] VaR & CVaR (NC=95%, 1 día)")
try:
    from modules.modulo_5_var import calcular_var_cvar
    res5 = calcular_var_cvar(close[tickers_ok])
    for t in tickers_ok:
        if t in res5:
            v95 = res5[t]['NC_95']
            vp  = float(v95['parametrico']['VaR_%'])
            vh  = float(v95['historico']['VaR_%'])
            cv  = float(v95['historico']['CVaR_%'])
            vmc = float(v95['montecarlo']['VaR_%'])
            print(f"    {t:6s}  Param={vp*100:.2f}%  Hist={vh*100:.2f}%  MC={vmc*100:.2f}%  CVaR={cv*100:.2f}%")
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

# ── M6: Markowitz ─────────────────────────────────────────────
print("\n[M6] Optimización Markowitz")
try:
    from modules.modulo_6_markowitz import optimizar_portafolio
    res6 = optimizar_portafolio(close[tickers_ok], tickers_ok)
    mvp  = res6['mvp']
    msr  = res6['msr']
    print(f"    MVP  vol={mvp['Volatilidad']*100:.2f}%  ret={mvp['Retorno']*100:.2f}%  Sharpe={mvp['Sharpe']:.3f}")
    print(f"    MSR  vol={msr['Volatilidad']*100:.2f}%  ret={msr['Retorno']*100:.2f}%  Sharpe={msr['Sharpe']:.3f}")
    pesos_str = "  ".join([f"{t}={w*100:.0f}%" for t, w in zip(tickers_ok, msr['pesos'])])
    print(f"    Pesos MSR: {pesos_str}")
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

# ── M7: Señales ───────────────────────────────────────────────
print("\n[M7] Semáforo de Señales (hoy)")
try:
    from modules.modulo_7_senales import tabla_semaforo_multi
    df7 = tabla_semaforo_multi(close[tickers_ok], tickers_ok)
    # Columnas disponibles
    cols7 = [c for c in ['Activo', 'Precio', 'Señal', 'Semáforo', 'Puntaje'] if c in df7.columns]
    print(df7[cols7].to_string(index=False))
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

# ── M8: Macro ─────────────────────────────────────────────────
print("\n[M8] Contexto Macro & Benchmark")
try:
    from modules.modulo_8_macro import obtener_contexto_macro
    res8 = obtener_contexto_macro(close, tickers_ok, ticker_benchmark=BENCHMARK)
    tabla8 = res8['tabla_metricas']
    df_macro = res8.get('macro', pd.DataFrame())
    if not tabla8.empty:
        cols8 = [c for c in ['Alpha Jensen (anual)', 'Beta', 'R²',
                              'Tracking Error (an.)', 'Information Ratio'] if c in tabla8.columns]
        print(tabla8[cols8].to_string())
    print(f"    Series macro disponibles: {list(df_macro.columns) if not df_macro.empty else 'ninguna'}")
    print("    OK")
except Exception as e:
    print(f"    ERROR: {e}")

print("\n" + "=" * 55)
print("  PIPELINE COMPLETO — TODOS LOS MÓDULOS PROBADOS")
print(f"  Dashboard disponible en: http://localhost:8050")
print("=" * 55)
