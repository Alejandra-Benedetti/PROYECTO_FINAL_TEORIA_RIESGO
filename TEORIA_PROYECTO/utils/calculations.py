# =============================================================
# utils/calculations.py
# RiskLabUSTA — Cálculos matemáticos, estadísticos y financieros
# =============================================================
# Cada módulo expone:
#   • limpiar_<modulo>(...)       → limpieza y validación de datos de entrada
#   • interpretar_<modulo>(...)   → texto listo para mostrar en la UI
# =============================================================

import numpy as np
import pandas as pd
import warnings

from scipy.stats import norm, jarque_bera, shapiro, linregress, probplot
from scipy.optimize import minimize

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# UTILIDADES GLOBALES DE LIMPIEZA (internas)
# ─────────────────────────────────────────────────────────────

def _limpiar_serie(s: pd.Series, nombre: str = "serie") -> tuple:
    """
    Limpieza básica aplicable a cualquier serie numérica:
      1. Convierte a numérico (coerce → NaN los no numéricos).
      2. Elimina NaN, inf y -inf.
      3. Elimina duplicados de índice manteniendo el último.
      4. Ordena por índice ascendente.
    Retorna (serie_limpia, reporte_dict).
    """
    original_len = len(s)
    s = pd.to_numeric(s, errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    reporte = {
        "nombre":          nombre,
        "filas_originales": original_len,
        "filas_eliminadas": original_len - len(s),
        "filas_finales":    len(s),
    }
    return s, reporte


def _limpiar_df(df: pd.DataFrame) -> tuple:
    """
    Limpieza básica para DataFrames multi-activo:
      1. Convierte a numérico.
      2. Elimina filas donde TODOS los valores son NaN.
      3. Rellena NaN internos con forward-fill luego backward-fill.
      4. Elimina columnas 100 % vacías.
      5. Ordena por índice.
    Retorna (df_limpio, reporte_dict).
    """
    original_shape = df.shape
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(how="all").sort_index()
    df = df.ffill().bfill()
    df = df.dropna(axis=1, how="all")
    reporte = {
        "shape_original":     original_shape,
        "shape_final":        df.shape,
        "columnas_eliminadas": original_shape[1] - df.shape[1],
        "filas_eliminadas":   original_shape[0] - df.shape[0],
    }
    return df, reporte


# =============================================================
# MÓDULO 1 — ANÁLISIS TÉCNICO
# =============================================================

def limpiar_tecnico(precios: pd.Series,
                    high: pd.Series = None,
                    low:  pd.Series = None) -> dict:
    """
    Limpia la serie de cierres y, opcionalmente, high/low para el estocástico.
      • Elimina precios <= 0.
      • Exige mínimo 50 observaciones.
      • Alinea close, high y low al índice común si se proveen.
    Retorna dict con series limpias, advertencias y reporte de calidad.
    """
    precios, rep = _limpiar_serie(precios, "close")
    precios = precios[precios > 0]

    advertencias = []
    if len(precios) < 200:
        advertencias.append(
            f"⚠️ Solo {len(precios)} observaciones — SMA_200 no estará disponible.")
    if len(precios) < 50:
        advertencias.append(
            "🚫 Menos de 50 observaciones — resultados poco confiables.")

    resultado = {"close": precios, "reporte_close": rep, "advertencias": advertencias}

    if high is not None and low is not None:
        high, rep_h = _limpiar_serie(high, "high")
        low,  rep_l = _limpiar_serie(low,  "low")
        idx = precios.index.intersection(high.index).intersection(low.index)
        resultado.update({
            "close":        precios.loc[idx],
            "high":         high.loc[idx],
            "low":          low.loc[idx],
            "reporte_high": rep_h,
            "reporte_low":  rep_l,
        })

    return resultado


def calcular_sma(precios, periodos=[20, 50, 200]):
    return pd.DataFrame(
        {f"SMA_{p}": precios.rolling(p).mean() for p in periodos})


def calcular_ema(precios, periodos=[12, 26]):
    return pd.DataFrame(
        {f"EMA_{p}": precios.ewm(span=p, adjust=False).mean() for p in periodos})


def calcular_rsi(precios, periodo=14):
    delta    = precios.diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.rolling(periodo).mean()
    avg_loss = loss.rolling(periodo).mean()
    rs       = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calcular_macd(precios, fast=12, slow=26, signal=9):
    ema_fast    = precios.ewm(span=fast,   adjust=False).mean()
    ema_slow    = precios.ewm(span=slow,   adjust=False).mean()
    macd        = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    hist        = macd - macd_signal
    return macd, macd_signal, hist


def calcular_bollinger(precios, period=20, std=2):
    sma   = precios.rolling(period).mean()
    dev   = precios.rolling(period).std()
    return sma + std * dev, sma, sma - std * dev


def calcular_estocastico(precios_high, precios_low, precios_close,
                          k_period=14, d_period=3):
    """Oscilador Estocástico (%K y %D)."""
    lowest_low   = precios_low.rolling(k_period).min()
    highest_high = precios_high.rolling(k_period).max()
    k = 100 * (precios_close - lowest_low) / (highest_high - lowest_low)
    d = k.rolling(d_period).mean()
    return k, d


def interpretar_tecnico(precios: pd.Series,
                         high: pd.Series = None,
                         low:  pd.Series = None) -> dict:
    """
    Calcula todos los indicadores técnicos y devuelve un dict de textos
    listos para mostrar en cada panel de la UI.
    Claves: 'sma', 'ema', 'rsi', 'macd', 'bollinger', 'estocastico', 'resumen'.
    """
    textos = {}
    p_ult  = float(precios.iloc[-1])

    # ── SMA
    smas = calcular_sma(precios).dropna()
    if not smas.empty:
        lineas = []
        for col in smas.columns:
            v   = float(smas[col].iloc[-1])
            pos = "por encima" if p_ult > v else "por debajo"
            lineas.append(f"  • {col}: {v:.2f} — precio {pos} ({(p_ult/v-1)*100:+.1f}%)")
        textos["sma"] = (
            f"📈 **Promedios Móviles Simples** | Precio actual: {p_ult:.2f}\n"
            + "\n".join(lineas)
        )

    # ── EMA
    emas = calcular_ema(precios).dropna()
    if not emas.empty:
        lineas = []
        for col in emas.columns:
            v   = float(emas[col].iloc[-1])
            pos = "por encima" if p_ult > v else "por debajo"
            lineas.append(f"  • {col}: {v:.2f} — precio {pos}")
        textos["ema"] = "📈 **EMAs**\n" + "\n".join(lineas)

    # ── RSI
    rsi_v = float(calcular_rsi(precios).dropna().iloc[-1])
    if rsi_v > 70:
        rsi_txt = "🔴 Zona de SOBRECOMPRA — posible corrección a la baja."
    elif rsi_v < 30:
        rsi_txt = "🟢 Zona de SOBREVENTA — posible rebote al alza."
    else:
        rsi_txt = "🟡 Zona NEUTRAL — sin señal extrema."
    textos["rsi"] = (
        f"📊 **RSI (14):** {rsi_v:.1f}\n{rsi_txt}\n"
        "ℹ️ Valores >70 = sobrecompra; <30 = sobreventa."
    )

    # ── MACD
    macd_l, sig_l, hist_l = calcular_macd(precios)
    macd_v = float(macd_l.dropna().iloc[-1])
    sig_v  = float(sig_l.dropna().iloc[-1])
    hist_v = float(hist_l.dropna().iloc[-1])
    cruce  = ("🟢 MACD por encima de la señal → momento alcista."
              if macd_v > sig_v else
              "🔴 MACD por debajo de la señal → momento bajista.")
    textos["macd"] = (
        f"📉 **MACD:** {macd_v:.4f} | Señal: {sig_v:.4f} | Histograma: {hist_v:.4f}\n"
        f"{cruce}\nℹ️ Histograma positivo = aceleración alcista; negativo = bajista."
    )

    # ── Bollinger
    upper, mid, lower = calcular_bollinger(precios)
    u_v = float(upper.dropna().iloc[-1])
    m_v = float(mid.dropna().iloc[-1])
    l_v = float(lower.dropna().iloc[-1])
    ancho = (u_v - l_v) / m_v * 100
    if p_ult >= u_v:
        bb_txt = "🔴 Precio en banda superior — posible sobrecompra o ruptura alcista."
    elif p_ult <= l_v:
        bb_txt = "🟢 Precio en banda inferior — posible sobreventa o ruptura bajista."
    else:
        pct = (p_ult - l_v) / (u_v - l_v) * 100
        bb_txt = f"🟡 Precio dentro de las bandas ({pct:.0f}% del rango)."
    textos["bollinger"] = (
        f"📐 **Bandas de Bollinger (20, 2σ)**\n"
        f"  Superior: {u_v:.2f} | Media: {m_v:.2f} | Inferior: {l_v:.2f} | "
        f"Ancho: {ancho:.1f}%\n{bb_txt}\n"
        "ℹ️ Ancho estrecho anticipa movimiento brusco (squeeze)."
    )

    # ── Estocástico
    if high is not None and low is not None:
        k_s, d_s = calcular_estocastico(high, low, precios)
        k_v = float(k_s.dropna().iloc[-1])
        d_v = float(d_s.dropna().iloc[-1])
        if k_v > 80 and k_v < d_v:
            est_txt = "🔴 %K cruzando a la baja en sobrecompra → señal de venta."
        elif k_v < 20 and k_v > d_v:
            est_txt = "🟢 %K cruzando al alza en sobreventa → señal de compra."
        else:
            est_txt = "🟡 Sin señal extrema en el estocástico."
        textos["estocastico"] = (
            f"🎯 **Estocástico (14,3)**\n  %K: {k_v:.1f} | %D: {d_v:.1f}\n{est_txt}\n"
            "ℹ️ Mide la posición del cierre respecto al rango reciente."
        )

    # ── Resumen
    n_alc = sum(1 for t in textos.values()
                if any(x in t for x in ["alcista", "rebote", "compra"]))
    n_baj = sum(1 for t in textos.values()
                if any(x in t for x in ["bajista", "corrección", "venta"]))
    if n_alc > n_baj:
        textos["resumen"] = "✅ Mayoría de indicadores apuntan a momentum ALCISTA."
    elif n_baj > n_alc:
        textos["resumen"] = "⚠️ Mayoría de indicadores apuntan a momentum BAJISTA."
    else:
        textos["resumen"] = "⚖️ Señales mixtas — sin dirección clara."

    return textos


# =============================================================
# MÓDULO 2 — RENDIMIENTOS Y ESTADÍSTICA DESCRIPTIVA
# =============================================================

def limpiar_rendimientos(precios: pd.Series) -> dict:
    """
    Limpia la serie de precios antes de calcular rendimientos.
      • Elimina precios <= 0 (log no definido).
      • Requiere mínimo 30 observaciones.
      • Detecta outliers extremos en rendimientos (|z| > 4).
      • Reporta gaps temporales > 7 días si el índice es DatetimeIndex.
    """
    precios, rep = _limpiar_serie(precios, "precios")
    precios = precios[precios > 0]
    advertencias = []

    r      = np.log(precios / precios.shift(1)).dropna()
    z      = (r - r.mean()) / r.std()
    n_out  = int((z.abs() > 4).sum())
    if n_out > 0:
        advertencias.append(
            f"⚠️ {n_out} rendimiento(s) con |z| > 4 detectado(s) — posibles errores de datos.")

    if isinstance(precios.index, pd.DatetimeIndex):
        gaps    = precios.index.to_series().diff().dt.days.dropna()
        max_gap = int(gaps.max())
        if max_gap > 7:
            advertencias.append(
                f"⚠️ Brecha temporal máxima de {max_gap} días en la serie.")

    if len(precios) < 30:
        advertencias.append("🚫 Menos de 30 observaciones — estadísticas poco confiables.")

    rep["advertencias"]          = advertencias
    rep["n_outliers_rendimientos"] = n_out
    return {"precios": precios, "reporte": rep}


def calcular_rendimientos(precios, metodo="log"):
    if metodo == "log":
        return np.log(precios / precios.shift(1)).dropna()
    return precios.pct_change().dropna()


def estadisticas_descriptivas(r):
    return {
        "media":           float(r.mean()),
        "mediana":         float(r.median()),
        "volatilidad":     float(r.std()),
        "min":             float(r.min()),
        "max":             float(r.max()),
        "skew":            float(r.skew()),
        "kurtosis_exceso": float(r.kurtosis()),
        "n":               len(r.dropna()),
    }


def volatilidad_anualizada(r):
    return float(r.std() * np.sqrt(252))


def rendimiento_anualizado(r):
    return float((1 + r.mean()) ** 252 - 1)


def hechos_estilizados(r):
    r            = r.dropna()
    abs_r        = r.abs()
    autocorr_abs = [float(abs_r.autocorr(lag=i)) for i in range(1, 6)]
    leverage     = float(r.corr(abs_r.shift(-1)))
    return {
        "colas_pesadas":            float(r.kurtosis()) > 1.0,
        "kurtosis_exceso":          float(r.kurtosis()),
        "asimetria":                float(r.skew()),
        "agrupamiento_volatilidad": np.mean(autocorr_abs) > 0.05,
        "autocorr_abs_lag1_5":      autocorr_abs,
        "efecto_apalancamiento":    leverage,
        "apalancamiento_negativo":  leverage < -0.05,
    }


def datos_qqplot(r):
    r = r.dropna()
    (osm, osr), _ = probplot(r, dist="norm")
    return {"teorico": list(osm), "observado": list(osr)}


def jarque_bera_test(r):
    stat, p = jarque_bera(r.dropna())
    return {
        "estadistico": float(stat), "p": float(p), "normal": p > 0.05,
        "interpretacion": (
            "No se rechaza normalidad (p > 0.05)"
            if p > 0.05 else
            "Se rechaza normalidad (p ≤ 0.05) — colas pesadas presentes"
        ),
    }


def shapiro_test(r):
    r = r.dropna().sample(min(len(r), 5000))
    stat, p = shapiro(r)
    return {
        "estadistico": float(stat), "p": float(p), "normal": p > 0.05,
        "interpretacion": (
            "No se rechaza normalidad (p > 0.05)"
            if p > 0.05 else
            "Se rechaza normalidad (p ≤ 0.05)"
        ),
    }


def interpretar_rendimientos(r: pd.Series, ticker: str = "Activo") -> str:
    """
    Texto completo para el panel de Rendimientos (Módulo 2).
    Cubre estadísticas, normalidad y hechos estilizados.
    """
    stats  = estadisticas_descriptivas(r)
    jb     = jarque_bera_test(r)
    sw     = shapiro_test(r)
    hechos = hechos_estilizados(r)
    ret_a  = rendimiento_anualizado(r) * 100
    vol_a  = volatilidad_anualizada(r) * 100

    dir_ret = "positivo 📈" if stats["media"] > 0 else "negativo 📉"

    skew = stats["skew"]
    txt_skew = (
        "asimetría positiva (cola derecha larga — ganancias extremas más frecuentes)."
        if skew > 0.5 else
        "asimetría negativa (cola izquierda larga — pérdidas extremas más frecuentes)."
        if skew < -0.5 else
        "distribución aproximadamente simétrica."
    )

    kurt = stats["kurtosis_exceso"]
    txt_kurt = (
        f"curtosis en exceso {kurt:.2f} → leptocúrtica (colas pesadas). "
        "Eventos extremos más frecuentes de lo esperado."
        if kurt > 1 else
        f"curtosis en exceso {kurt:.2f} → próxima a la normal."
    )

    if not jb["normal"] and not sw["normal"]:
        txt_norm = "❌ Ambas pruebas rechazan normalidad — modelos gaussianos subestimarán el riesgo."
    elif jb["normal"] and sw["normal"]:
        txt_norm = "✅ Ambas pruebas no rechazan normalidad."
    else:
        txt_norm = "⚠️ Resultados mixtos — interpretar con cautela."

    txt_cluster = (
        "✅ Agrupamiento de volatilidad detectado: periodos turbulentos tienden a persistir."
        if hechos["agrupamiento_volatilidad"] else
        "No se detecta agrupamiento de volatilidad claro."
    )
    txt_leverage = (
        "✅ Efecto apalancamiento negativo: caídas generan más volatilidad que subidas equivalentes."
        if hechos["apalancamiento_negativo"] else
        "No se detecta efecto apalancamiento significativo."
    )

    return (
        f"### 📊 Rendimientos — {ticker}\n\n"
        f"**Rendimiento anualizado:** {ret_a:+.2f}%  |  **Volatilidad anualizada:** {vol_a:.2f}%\n\n"
        f"El rendimiento diario promedio es {dir_ret} ({stats['media']*100:+.4f}%), "
        f"con desviación estándar diaria de {stats['volatilidad']*100:.4f}%.\n\n"
        f"**Forma de la distribución:** {txt_skew} Presenta {txt_kurt}\n\n"
        f"**Pruebas de normalidad:**\n"
        f"  • Jarque-Bera: estadístico={jb['estadistico']:.2f}, p={jb['p']:.4f}\n"
        f"  • Shapiro-Wilk: estadístico={sw['estadistico']:.4f}, p={sw['p']:.4f}\n"
        f"  {txt_norm}\n\n"
        f"**Hechos estilizados:**\n"
        f"  • Colas pesadas: {'Sí ✅' if hechos['colas_pesadas'] else 'No'}\n"
        f"  • {txt_cluster}\n"
        f"  • {txt_leverage}\n\n"
        f"*Rango observado: [{stats['min']*100:.2f}%, {stats['max']*100:.2f}%] "
        f"en {stats['n']} observaciones.*"
    )


# =============================================================
# MÓDULO 3 — ARCH / GARCH
# =============================================================

def limpiar_garch(r: pd.Series) -> dict:
    """
    Limpia la serie de rendimientos para modelado GARCH.
      • Requiere mínimo 100 observaciones.
      • Detecta rachas de ceros (posible illiquidez).
      • Verifica presencia de efectos ARCH vía autocorr de r².
    """
    r, rep = _limpiar_serie(r, "rendimientos_garch")
    advertencias = []

    if len(r) < 100:
        advertencias.append("🚫 Menos de 100 observaciones — modelo GARCH no confiable.")

    n_ceros   = int((r == 0).sum())
    pct_ceros = n_ceros / len(r) * 100
    if pct_ceros > 5:
        advertencias.append(
            f"⚠️ {pct_ceros:.1f}% de rendimientos son 0 — posible baja liquidez.")

    ac_r2    = float((r ** 2).autocorr(lag=1))
    hay_arch = ac_r2 > 0.05
    if not hay_arch:
        advertencias.append(
            "ℹ️ Autocorrelación en r² baja — efectos ARCH pueden ser débiles.")

    rep["advertencias"]      = advertencias
    rep["n_ceros"]           = n_ceros
    rep["autocorr_r2_lag1"]  = ac_r2
    rep["hay_arch"]          = hay_arch
    return {"rendimientos": r, "reporte": rep}


def estimar_garch(r, p=1, q=1, vol="Garch"):
    try:
        from arch import arch_model
        r_scaled = r.dropna() * 100
        model    = arch_model(r_scaled, vol=vol, p=p, q=q)
        res      = model.fit(disp="off")
        alpha    = float(res.params.get("alpha[1]", 0))
        beta     = float(res.params.get("beta[1]",  0))
        gamma    = float(res.params.get("gamma[1]", 0))
        return {
            "especificacion":          f"{vol}({p},{q})",
            "omega":                   float(res.params.get("omega", 0)),
            "alpha":                   alpha,
            "beta":                    beta,
            "gamma":                   gamma,
            "persistencia":            alpha + beta,
            "log_likelihood":          float(res.loglikelihood),
            "aic":                     float(res.aic),
            "bic":                     float(res.bic),
            "residuos_estandarizados": res.std_resid,
            "varianza_condicional":    res.conditional_volatility ** 2,
            "resumen":                 res.summary().as_text(),
        }
    except Exception as e:
        return {"error": str(e)}


def comparar_modelos_garch(r):
    specs = [
        {"p": 1, "q": 0, "vol": "ARCH"},
        {"p": 1, "q": 1, "vol": "Garch"},
        {"p": 1, "q": 1, "vol": "EGARCH"},
    ]
    rows = []
    for s in specs:
        res = estimar_garch(r, **s)
        if "error" not in res:
            rows.append({
                "Especificación": res["especificacion"],
                "Log-Likelihood": res["log_likelihood"],
                "AIC":            res["aic"],
                "BIC":            res["bic"],
                "Persistencia":   res["persistencia"],
                "Alpha":          res["alpha"],
                "Beta":           res["beta"],
            })
    return rows


def pronostico_volatilidad_garch(r, horizonte=10):
    try:
        from arch import arch_model
        r_scaled  = r.dropna() * 100
        res       = arch_model(r_scaled, vol="Garch", p=1, q=1).fit(disp="off")
        forecast  = res.forecast(horizon=horizonte)
        var_pred  = forecast.variance.dropna().iloc[-1].values
        vol_pred  = np.sqrt(var_pred) / 100
        return {
            "horizonte":          horizonte,
            "volatilidad_diaria": list(vol_pred),
            "volatilidad_anual":  list(vol_pred * np.sqrt(252)),
        }
    except Exception as e:
        return {"error": str(e)}


def interpretar_garch(r: pd.Series, ticker: str = "Activo") -> str:
    """Texto para el panel ARCH/GARCH (Módulo 3)."""
    limpieza = limpiar_garch(r)
    r_clean  = limpieza["rendimientos"]
    rep      = limpieza["reporte"]
    ac_r2    = rep["autocorr_r2_lag1"]

    just = (
        f"La autocorrelación de r² en lag 1 es {ac_r2:.3f}. "
        + ("Se detectan efectos ARCH: la volatilidad se agrupa en el tiempo → "
           "justifica GARCH."
           if rep["hay_arch"] else
           "Efectos ARCH débiles en este activo.")
    )

    tabla = comparar_modelos_garch(r_clean)
    if tabla:
        mejor     = min(tabla, key=lambda x: x["AIC"])
        txt_tabla = "\n".join(
            f"  • {m['Especificación']}: AIC={m['AIC']:.1f}, "
            f"BIC={m['BIC']:.1f}, Persistencia={m['Persistencia']:.3f}"
            for m in tabla
        )
        txt_mejor = f"\n✅ Mejor modelo (AIC): {mejor['Especificación']}"
        pers = mejor["Persistencia"]
        txt_pers = (
            "⚠️ Persistencia muy alta (>0.95): shocks tardan mucho en disiparse."
            if pers > 0.95 else
            "ℹ️ Persistencia moderada-alta: shocks se disipan lentamente."
            if pers > 0.80 else
            "✅ Persistencia moderada: volatilidad revierte con relativa rapidez."
        )
    else:
        txt_tabla = "  No fue posible estimar (¿librería `arch` instalada?)."
        txt_mejor = txt_pers = ""

    pron = pronostico_volatilidad_garch(r_clean, horizonte=5)
    if "error" not in pron:
        pron_txt = "\n".join(
            f"  Día {i+1}: {v*100:.3f}% diaria  "
            f"({pron['volatilidad_anual'][i]*100:.1f}% anual)"
            for i, v in enumerate(pron["volatilidad_diaria"])
        )
        txt_pron = f"**Pronóstico de volatilidad (5 días):**\n{pron_txt}"
    else:
        txt_pron = "Pronóstico no disponible."

    adv = "\n".join(rep.get("advertencias", [])) or "Ninguna."

    return (
        f"### 🌊 ARCH/GARCH — {ticker}\n\n"
        f"**Justificación:** {just}\n\n"
        f"**Comparativa de modelos:**\n{txt_tabla}{txt_mejor}\n{txt_pers}\n\n"
        f"{txt_pron}\n\n"
        f"**Advertencias:** {adv}"
    )


# =============================================================
# MÓDULO 4 — CAPM Y BETA
# =============================================================

def limpiar_capm(r_activo: pd.Series, r_mercado: pd.Series) -> dict:
    """
    Alinea y limpia activo e índice de mercado.
      • Alinea fechas al índice común.
      • Exige mínimo 60 observaciones coincidentes.
      • Reporta el número de fechas descartadas por desalineación.
    """
    ra, _ = _limpiar_serie(r_activo,  "r_activo")
    rm, _ = _limpiar_serie(r_mercado, "r_mercado")
    idx   = ra.index.intersection(rm.index)
    perdidas = len(ra) - len(idx)

    advertencias = []
    if len(idx) < 60:
        advertencias.append(
            f"🚫 Solo {len(idx)} observaciones coincidentes — Beta poco confiable.")
    if perdidas > 0:
        advertencias.append(
            f"ℹ️ {perdidas} fechas descartadas por desalineación.")

    return {
        "r_activo":    ra.loc[idx],
        "r_mercado":   rm.loc[idx],
        "n_comunes":   len(idx),
        "advertencias": advertencias,
    }


def calcular_capm(r_activo, r_mercado, rf=0.0):
    x = r_mercado - rf
    y = r_activo  - rf
    slope, intercept, r, p, se = linregress(x, y)
    ret_esp = rf * 252 + slope * (rendimiento_anualizado(r_mercado) - rf * 252)
    clasificacion = (
        "Agresivo (β > 1.1)"    if slope > 1.1 else
        "Defensivo (β < 0.9)"   if slope < 0.9 else
        "Neutro (0.9 ≤ β ≤ 1.1)"
    )
    return {
        "beta":                   float(slope),
        "alpha_anual":            float(intercept * 252),
        "r2":                     float(r**2),
        "p_value":                float(p),
        "error_estandar":         float(se),
        "retorno_esperado_anual": float(ret_esp),
        "clasificacion":          clasificacion,
    }


def riesgo_sistematico_no_sistematico(r_activo, r_mercado):
    capm        = calcular_capm(r_activo, r_mercado)
    beta        = capm["beta"]
    var_total   = float(r_activo.var())
    var_mercado = float(r_mercado.var())
    var_sist    = beta**2 * var_mercado
    var_no_sist = max(var_total - var_sist, 0)
    return {
        "var_total":          var_total,
        "var_sistematico":    var_sist,
        "var_no_sistematico": var_no_sist,
        "pct_sistematico":    var_sist    / var_total if var_total > 0 else 0,
        "pct_no_sistematico": var_no_sist / var_total if var_total > 0 else 0,
    }


def interpretar_capm(r_activo: pd.Series,
                      r_mercado: pd.Series,
                      rf: float = 0.04,
                      ticker: str = "Activo",
                      benchmark: str = "Índice") -> str:
    """Texto para el panel CAPM (Módulo 4)."""
    lim  = limpiar_capm(r_activo, r_mercado)
    ra   = lim["r_activo"]
    rm   = lim["r_mercado"]
    capm = calcular_capm(ra, rm, rf / 252)
    risg = riesgo_sistematico_no_sistematico(ra, rm)

    beta    = capm["beta"]
    alpha   = capm["alpha_anual"]
    r2      = capm["r2"]
    ret_esp = capm["retorno_esperado_anual"] * 100
    ret_r   = rendimiento_anualizado(ra) * 100

    txt_beta = (
        f"β = {beta:.3f} → **Agresivo**: amplifica movimientos del mercado "
        f"(+1% mercado ≈ +{beta:.2f}% {ticker})."
        if beta > 1.1 else
        f"β = {beta:.3f} → **Defensivo**: menor sensibilidad al mercado "
        f"(-1% mercado ≈ -{beta:.2f}% {ticker})."
        if beta < 0.9 else
        f"β = {beta:.3f} → **Neutro**: sigue de cerca al {benchmark}."
    )

    txt_alpha = (
        f"α anual = {alpha*100:.2f}% → Alpha **positivo**: retorno superior al esperado por riesgo."
        if alpha > 0.01 else
        f"α anual = {alpha*100:.2f}% → Alpha **negativo**: retorno inferior al esperado."
        if alpha < -0.01 else
        f"α anual = {alpha*100:.2f}% → Alpha no significativo económicamente."
    )

    txt_r2 = (
        f"R² = {r2:.3f}: el {r2*100:.1f}% de la varianza de {ticker} "
        "es explicado por el mercado. " +
        ("Alta correlación." if r2 > 0.7 else
         "Baja correlación — domina el riesgo no sistemático." if r2 < 0.3 else
         "Correlación moderada.")
    )

    pct_s  = risg["pct_sistematico"]   * 100
    pct_ns = risg["pct_no_sistematico"] * 100
    adv    = "\n".join(lim["advertencias"]) or "Ninguna."

    return (
        f"### 📐 CAPM y Beta — {ticker} vs {benchmark}\n\n"
        f"**{txt_beta}**\n{txt_alpha}\n{txt_r2}\n\n"
        f"**Retorno esperado (CAPM):** {ret_esp:.2f}%  |  "
        f"**Retorno real observado:** {ret_r:.2f}%\n\n"
        f"**Descomposición del riesgo:**\n"
        f"  • Sistemático (no diversificable): {pct_s:.1f}%\n"
        f"  • No sistemático (diversificable):  {pct_ns:.1f}%\n\n"
        "ℹ️ El riesgo no sistemático se elimina con diversificación; "
        f"el sistemático ({pct_s:.1f}%) persiste en cualquier portafolio.\n\n"
        f"**Advertencias:** {adv}"
    )


# =============================================================
# MÓDULO 5 — VaR y CVaR
# =============================================================

def limpiar_var(r: pd.Series) -> dict:
    """
    Limpia la serie de rendimientos para cálculo de VaR.
      • Exige mínimo 252 observaciones para VaR histórico robusto.
      • Detecta outliers extremos (|r| > 15%).
    """
    r, rep = _limpiar_serie(r, "rendimientos_var")
    advertencias = []

    n_ext = int((r.abs() > 0.15).sum())
    if n_ext > 0:
        advertencias.append(
            f"⚠️ {n_ext} observación(es) con |r| > 15% — pueden inflar el VaR histórico.")
    if len(r) < 252:
        advertencias.append(
            f"⚠️ Solo {len(r)} obs. — se recomiendan al menos 252 para VaR histórico robusto.")

    rep["advertencias"] = advertencias
    rep["n_extremos"]   = n_ext
    return {"rendimientos": r, "reporte": rep}


def var_parametrico(r, confidence=0.95):
    mu, sigma = r.mean(), r.std()
    z    = norm.ppf(1 - confidence)
    var  = -(mu + z * sigma)
    cvar = -(mu + sigma * norm.pdf(z) / (1 - confidence))
    return {"VaR": float(var), "CVaR": float(cvar), "metodo": "parametrico"}


def var_historico(r, confidence=0.95):
    var  = -np.percentile(r, (1 - confidence) * 100)
    cvar = -r[r <= -var].mean()
    return {"VaR": float(var), "CVaR": float(cvar), "metodo": "historico"}


def var_montecarlo(r, confidence=0.95, sims=10000):
    mu, sigma = r.mean(), r.std()
    sim  = np.random.normal(mu, sigma, sims)
    var  = -np.percentile(sim, (1 - confidence) * 100)
    cvar = -sim[sim <= -var].mean()
    return {"VaR": float(var), "CVaR": float(cvar), "metodo": "montecarlo", "sims": sims}


def var_anualizado(var_diario):
    return float(var_diario * np.sqrt(252))


def tabla_var_completa(r, niveles=(0.95, 0.99)):
    rows = []
    for conf in niveles:
        for fn in [var_parametrico, var_historico, var_montecarlo]:
            res = fn(r, confidence=conf)
            rows.append({
                "Confianza":   f"{int(conf*100)}%",
                "Método":      res["metodo"].capitalize(),
                "VaR Diario":  res["VaR"],
                "CVaR Diario": res["CVaR"],
                "VaR Anual":   var_anualizado(res["VaR"]),
                "CVaR Anual":  var_anualizado(res["CVaR"]),
            })
    return rows


def backtesting_kupiec(r, var_series, confidence=0.95):
    from scipy.stats import chi2
    exceedances = (r < -var_series).sum()
    n     = len(r)
    p_obs = exceedances / n
    p_exp = 1 - confidence
    if p_obs in (0, 1):
        lr = 0.0
    else:
        lr = -2 * (
            np.log((1-p_exp)**(n-exceedances) * p_exp**exceedances)
            - np.log((1-p_obs)**(n-exceedances) * p_obs**exceedances)
        )
    p_value = 1 - chi2.cdf(lr, df=1)
    return {
        "excepciones":    int(exceedances),
        "n":              n,
        "tasa_observada": float(p_obs),
        "tasa_esperada":  float(p_exp),
        "LR_stat":        float(lr),
        "p_value":        float(p_value),
        "modelo_valido":  p_value > 0.05,
    }


def interpretar_var(r: pd.Series,
                     capital: float = 1_000_000,
                     ticker: str = "Portafolio") -> str:
    """Texto para el panel VaR/CVaR (Módulo 5)."""
    lim    = limpiar_var(r)
    r_cl   = lim["rendimientos"]
    tabla  = tabla_var_completa(r_cl)

    lineas = []
    for row in tabla:
        perd = row["VaR Diario"] * capital
        lineas.append(
            f"  • {row['Confianza']} {row['Método']:12s}: "
            f"VaR diario={row['VaR Diario']*100:.3f}%  "
            f"(≈ ${perd:,.0f})  |  CVaR={row['CVaR Diario']*100:.3f}%"
        )

    var95_consenso = np.mean([
        var_parametrico(r_cl, 0.95)["VaR"],
        var_historico(r_cl,   0.95)["VaR"],
        var_montecarlo(r_cl,  0.95)["VaR"],
    ])
    adv = "\n".join(lim["reporte"].get("advertencias", [])) or "Ninguna."

    return (
        f"### 🔴 VaR y CVaR — {ticker}\n\n"
        f"**Tabla comparativa** (capital de referencia: ${capital:,.0f}):\n"
        + "\n".join(lineas) +
        f"\n\n**VaR 95% consenso diario:** {var95_consenso*100:.3f}% "
        f"(≈ ${var95_consenso*capital:,.0f})\n\n"
        "**Cómo interpretar:**\n"
        "  • VaR 95%: en condiciones normales, la pérdida diaria no superará "
        f"este valor 95 de cada 100 días.\n"
        "  • CVaR (Expected Shortfall): pérdida promedio en el peor 5% de días "
        "— siempre mayor que el VaR.\n"
        "  • El método paramétrico asume normalidad; con colas pesadas, "
        "histórico y Monte Carlo son más conservadores y realistas.\n\n"
        f"**Advertencias:** {adv}"
    )


# =============================================================
# MÓDULO 6 — MARKOWITZ
# =============================================================

def limpiar_markowitz(df: pd.DataFrame) -> dict:
    """
    Limpia el DataFrame multi-activo para Markowitz.
      • Exige al menos 2 activos y 60 observaciones comunes.
      • Elimina activos con >20% de NaN.
      • Verifica que la matriz de covarianza sea definida positiva.
    """
    df, rep = _limpiar_df(df)
    advertencias = []

    pct_nan      = df.isnull().mean()
    activos_malos = pct_nan[pct_nan > 0.20].index.tolist()
    if activos_malos:
        df = df.drop(columns=activos_malos)
        advertencias.append(
            f"⚠️ Activos eliminados por >20% NaN: {', '.join(activos_malos)}")

    if df.shape[1] < 2:
        advertencias.append("🚫 Se necesitan al menos 2 activos.")
    if df.shape[0] < 60:
        advertencias.append(
            f"⚠️ Solo {df.shape[0]} observaciones — frontera eficiente puede ser inestable.")

    try:
        np.linalg.cholesky((df.cov() * 252).values)
    except np.linalg.LinAlgError:
        advertencias.append(
            "⚠️ Matriz de covarianza no definida positiva — posibles activos colineales.")

    rep["advertencias"]       = advertencias
    rep["activos_eliminados"] = activos_malos
    return {"rendimientos": df, "reporte": rep}


def optimizar_portafolio(r, rf=0.04, n=10000):
    mu, cov  = r.mean() * 252, r.cov() * 252
    n_assets = len(mu)
    resultados = []
    for _ in range(n):
        w  = np.random.random(n_assets); w /= w.sum()
        ret    = float(np.dot(w, mu))
        vol    = float(np.sqrt(w @ cov.values @ w))
        sharpe = (ret - rf) / vol if vol > 0 else 0.0
        resultados.append({"weights": w, "return": ret, "volatility": vol, "sharpe": sharpe})
    best = max(resultados, key=lambda x: x["sharpe"])
    return {"portafolio_optimo": best, "nube": resultados,
            "tickers": list(r.columns) if isinstance(r, pd.DataFrame) else None}


def portafolio_minima_varianza(r):
    mu, cov = r.mean() * 252, r.cov() * 252
    n  = len(mu)
    res = minimize(lambda w: w @ cov.values @ w, np.ones(n)/n,
                   method="SLSQP", bounds=[(0,1)]*n,
                   constraints=[{"type":"eq","fun":lambda w:w.sum()-1}])
    w   = res.x
    ret = float(np.dot(w, mu))
    vol = float(np.sqrt(w @ cov.values @ w))
    return {"weights": w, "return": ret, "volatility": vol,
            "sharpe": (ret-0.04)/vol if vol>0 else 0,
            "tickers": list(r.columns) if isinstance(r, pd.DataFrame) else None}


def portafolio_maximo_sharpe(r, rf=0.04):
    mu, cov = r.mean() * 252, r.cov() * 252
    n  = len(mu)
    def neg_sharpe(w):
        ret = np.dot(w, mu); vol = np.sqrt(w @ cov.values @ w)
        return -(ret-rf)/vol if vol>0 else 0.0
    res = minimize(neg_sharpe, np.ones(n)/n, method="SLSQP",
                   bounds=[(0,1)]*n,
                   constraints=[{"type":"eq","fun":lambda w:w.sum()-1}])
    w   = res.x
    ret = float(np.dot(w, mu))
    vol = float(np.sqrt(w @ cov.values @ w))
    return {"weights": w, "return": ret, "volatility": vol,
            "sharpe": (ret-rf)/vol if vol>0 else 0,
            "tickers": list(r.columns) if isinstance(r, pd.DataFrame) else None}


def portafolio_objetivo(r, ret_objetivo, rf=0.04):
    mu, cov = r.mean()*252, r.cov()*252
    n = len(mu)
    res = minimize(lambda w: w @ cov.values @ w, np.ones(n)/n,
                   method="SLSQP", bounds=[(0,1)]*n,
                   constraints=[
                       {"type":"eq","fun":lambda w:w.sum()-1},
                       {"type":"eq","fun":lambda w:np.dot(w,mu)-ret_objetivo},
                   ])
    if not res.success:
        return None
    w   = res.x
    vol = float(np.sqrt(w @ cov.values @ w))
    return {"weights": w, "return": ret_objetivo, "volatility": vol,
            "sharpe": (ret_objetivo-rf)/vol if vol>0 else 0,
            "tickers": list(r.columns) if isinstance(r, pd.DataFrame) else None}


def matriz_correlacion(r):
    return r.corr()


def interpretar_markowitz(r: pd.DataFrame, rf: float = 0.04) -> str:
    """Texto para el panel Markowitz (Módulo 6)."""
    lim     = limpiar_markowitz(r)
    r_cl    = lim["rendimientos"]
    tickers = list(r_cl.columns)

    pmv  = portafolio_minima_varianza(r_cl)
    pms  = portafolio_maximo_sharpe(r_cl, rf)
    corr = matriz_correlacion(r_cl)

    fmt_w = lambda pf: ", ".join(
        f"{tickers[i]}: {pf['weights'][i]*100:.1f}%" for i in range(len(tickers)))

    corr_vals = corr.values[np.triu_indices_from(corr.values, k=1)]
    cm = float(np.mean(corr_vals))
    txt_corr = (
        f"Correlación promedio: {cm:.3f} — "
        + ("alta → diversificación limitada."    if cm > 0.7 else
           "moderada → diversificación parcial." if cm > 0.3 else
           "baja → excelente potencial de diversificación.")
    )

    adv = "\n".join(lim["reporte"].get("advertencias", [])) or "Ninguna."

    return (
        f"### 📈 Frontera Eficiente — Markowitz\n\n"
        f"**Activos:** {', '.join(tickers)}\n\n"
        f"**🟦 Mínima Varianza:**\n"
        f"  {fmt_w(pmv)}\n"
        f"  Retorno: {pmv['return']*100:.2f}%  |  "
        f"Volatilidad: {pmv['volatility']*100:.2f}%  |  "
        f"Sharpe: {pmv['sharpe']:.3f}\n\n"
        f"**🟨 Máximo Sharpe:**\n"
        f"  {fmt_w(pms)}\n"
        f"  Retorno: {pms['return']*100:.2f}%  |  "
        f"Volatilidad: {pms['volatility']*100:.2f}%  |  "
        f"Sharpe: {pms['sharpe']:.3f}\n\n"
        f"**Diversificación:** {txt_corr}\n\n"
        "ℹ️ Máximo Sharpe = mejor retorno por unidad de riesgo. "
        "Mínima Varianza = mínimo riesgo sin restricción de retorno.\n\n"
        f"**Advertencias:** {adv}"
    )


# =============================================================
# MÓDULO 7 — SEÑALES DE TRADING
# =============================================================

COMPRA, VENTA, NEUTRAL = 1, -1, 0


def limpiar_señales(precios: pd.Series,
                    high: pd.Series = None,
                    low:  pd.Series = None) -> dict:
    """
    Limpieza para el módulo de señales.
      • Exige mínimo 200 observaciones (SMA_200).
      • Detecta precios estancados (>5 días consecutivos sin cambio).
      • Alinea high/low/close si se proveen.
    """
    precios, rep = _limpiar_serie(precios, "close_señales")
    precios = precios[precios > 0]
    advertencias = []

    if len(precios) < 200:
        advertencias.append(
            f"⚠️ {len(precios)} obs. — SMA_200 no disponible; "
            "cruce de medias puede ser impreciso.")

    streak = int(
        (precios.diff() == 0).astype(int)
        .groupby((precios.diff() != 0).cumsum()).sum().max()
    )
    if streak > 5:
        advertencias.append(
            f"⚠️ Precio estancado {streak} días consecutivos — posible baja liquidez.")

    resultado = {"close": precios, "advertencias": advertencias, "reporte": rep}

    if high is not None and low is not None:
        high, _ = _limpiar_serie(high, "high_señales")
        low,  _ = _limpiar_serie(low,  "low_señales")
        idx = precios.index.intersection(high.index).intersection(low.index)
        resultado.update({"close": precios.loc[idx],
                           "high":  high.loc[idx],
                           "low":   low.loc[idx]})
    return resultado


def señal_rsi(rsi, sob_compra=70, sob_venta=30):
    if rsi < sob_venta:  return COMPRA
    if rsi > sob_compra: return VENTA
    return NEUTRAL


def señal_macd(macd, signal):
    if macd > signal: return COMPRA
    if macd < signal: return VENTA
    return NEUTRAL


def señal_bollinger(precio, upper, lower):
    if precio <= lower: return COMPRA
    if precio >= upper: return VENTA
    return NEUTRAL


def señal_cruce_medias(sma_corta, sma_larga):
    if sma_corta > sma_larga: return COMPRA
    if sma_corta < sma_larga: return VENTA
    return NEUTRAL


def señal_estocastico(k, d, zona_alta=80, zona_baja=20):
    if k > d and k < zona_baja:  return COMPRA
    if k < d and k > zona_alta:  return VENTA
    return NEUTRAL


def consolidar_señales(señales):
    score = sum(señales.values()) / len(señales)
    if score > 0.3:  return COMPRA, score
    if score < -0.3: return VENTA,  score
    return NEUTRAL, score


def interpretar_señal(señal, score=None):
    texto = {COMPRA: "🟢 COMPRA", VENTA: "🔴 VENTA", NEUTRAL: "🟡 NEUTRAL"}[señal]
    if score is not None:
        texto += f"  (score: {score:.2f})"
    return texto


def evaluar_señales_activo(precios, high=None, low=None,
                            rsi_ob=70, rsi_os=30,
                            sma_corta=50, sma_larga=200,
                            est_alta=80, est_baja=20):
    rsi_s            = calcular_rsi(precios)
    macd_l, sig_l, _ = calcular_macd(precios)
    upper, _, lower  = calcular_bollinger(precios)
    smas             = calcular_sma(precios, [sma_corta, sma_larga])

    p   = float(precios.iloc[-1])
    rv  = float(rsi_s.dropna().iloc[-1])
    mv  = float(macd_l.dropna().iloc[-1])
    sv  = float(sig_l.dropna().iloc[-1])
    uv  = float(upper.dropna().iloc[-1])
    lv  = float(lower.dropna().iloc[-1])
    sc  = float(smas[f"SMA_{sma_corta}"].dropna().iloc[-1])
    sl  = float(smas[f"SMA_{sma_larga}"].dropna().iloc[-1])

    señales = {
        "MACD":      señal_macd(mv, sv),
        "RSI":       señal_rsi(rv, rsi_ob, rsi_os),
        "Bollinger": señal_bollinger(p, uv, lv),
        "Medias":    señal_cruce_medias(sc, sl),
    }

    k_ult = d_ult = None
    if high is not None and low is not None:
        k, d  = calcular_estocastico(high, low, precios)
        k_ult = float(k.dropna().iloc[-1])
        d_ult = float(d.dropna().iloc[-1])
        señales["Estocastico"] = señal_estocastico(k_ult, d_ult, est_alta, est_baja)

    consolidada, score = consolidar_señales(señales)
    return {
        "señales_detalle":   señales,
        "señal_consolidada": consolidada,
        "score":             score,
        "interpretacion":    interpretar_señal(consolidada, score),
        "valores": {
            "precio": p, "RSI": rv, "MACD": mv, "MACD_signal": sv,
            "Bollinger_upper": uv, "Bollinger_lower": lv,
            f"SMA_{sma_corta}": sc, f"SMA_{sma_larga}": sl,
            "Stoch_K": k_ult, "Stoch_D": d_ult,
        },
    }


def interpretar_señales(precios: pd.Series,
                         high: pd.Series = None,
                         low:  pd.Series = None,
                         ticker: str = "Activo",
                         rsi_ob=70, rsi_os=30,
                         sma_corta=50, sma_larga=200) -> str:
    """Texto para el panel de Señales (Módulo 7)."""
    lim   = limpiar_señales(precios, high, low)
    close = lim["close"]
    h     = lim.get("high")
    l     = lim.get("low")

    ev = evaluar_señales_activo(close, h, l, rsi_ob, rsi_os, sma_corta, sma_larga)

    MAP = {COMPRA: "🟢 COMPRA", VENTA: "🔴 VENTA", NEUTRAL: "🟡 NEUTRAL"}
    NOMBRES = {
        "MACD":        "Cruce MACD",
        "RSI":         "RSI",
        "Bollinger":   "Bandas de Bollinger",
        "Medias":      f"Cruce medias (SMA{sma_corta}/SMA{sma_larga})",
        "Estocastico": "Oscilador Estocástico",
    }
    DESC = {COMPRA: "señal de compra", VENTA: "señal de venta", NEUTRAL: "sin señal"}

    lineas = [
        f"  • {MAP[s]}  {NOMBRES.get(n, n)} → {DESC[s]}"
        for n, s in ev["señales_detalle"].items()
    ]

    cons  = ev["señal_consolidada"]
    score = ev["score"]
    if cons == COMPRA:
        txt_cons = (f"✅ **COMPRA** (score={score:.2f}) — mayoría de indicadores alcistas. "
                    "Confirme con volumen antes de operar.")
    elif cons == VENTA:
        txt_cons = (f"⛔ **VENTA** (score={score:.2f}) — presión bajista dominante. "
                    "Evalúe stop-loss o reducción de exposición.")
    else:
        txt_cons = (f"⚖️ **NEUTRAL** (score={score:.2f}) — señales mixtas. "
                    "Espere confirmación antes de operar.")

    vals = ev["valores"]
    adv  = "\n".join(lim["advertencias"]) or "Ninguna."

    return (
        f"### 🚦 Panel de Señales — {ticker}\n\n"
        f"Precio: {vals['precio']:.2f}  |  RSI: {vals['RSI']:.1f}  |  "
        f"MACD: {vals['MACD']:.4f}\n\n"
        "**Señales individuales:**\n" + "\n".join(lineas) + "\n\n"
        f"**Señal consolidada:** {txt_cons}\n\n"
        "⚠️ *Señales indicativas — no son recomendación de inversión.*\n\n"
        f"**Advertencias:** {adv}"
    )


# =============================================================
# MÓDULO 8 — MACRO Y BENCHMARK
# =============================================================

def limpiar_benchmark(r_portafolio: pd.Series,
                       r_benchmark:  pd.Series,
                       precios_portafolio: pd.Series = None) -> dict:
    """
    Limpia y alinea portafolio vs benchmark.
      • Alinea al índice común (inner join).
      • Exige mínimo 60 observaciones comunes.
      • Reporta fechas descartadas.
    """
    rp, _ = _limpiar_serie(r_portafolio, "r_portafolio")
    rb, _ = _limpiar_serie(r_benchmark,  "r_benchmark")
    idx   = rp.index.intersection(rb.index)
    rp, rb = rp.loc[idx], rb.loc[idx]

    advertencias = []
    if len(idx) < 60:
        advertencias.append(f"⚠️ Solo {len(idx)} obs. comunes — métricas poco robustas.")
    gaps = len(r_portafolio) - len(idx)
    if gaps > 0:
        advertencias.append(f"ℹ️ {gaps} fechas del portafolio sin datos del benchmark descartadas.")

    resultado = {"r_portafolio": rp, "r_benchmark": rb, "advertencias": advertencias}
    if precios_portafolio is not None:
        pp, _ = _limpiar_serie(precios_portafolio, "precios_portafolio")
        resultado["precios_portafolio"] = pp[pp > 0]
    return resultado


def sharpe_ratio(r, rf=0.04):
    rf_d = rf / 252
    return float(np.sqrt(252) * (r.mean() - rf_d) / r.std())


def sortino_ratio(r, rf=0.04):
    rf_d     = rf / 252
    downside = r[r < 0].std()
    if downside == 0: return 0.0
    return float(np.sqrt(252) * (r.mean() - rf_d) / downside)


def calmar_ratio(r, precios):
    mdd = abs(max_drawdown(precios))
    if mdd == 0: return 0.0
    return float(rendimiento_anualizado(r) / mdd)


def omega_ratio(r, umbral=0.0):
    ganancias = r[r > umbral] - umbral
    perdidas  = umbral - r[r <= umbral]
    if perdidas.sum() == 0: return np.inf
    return float(ganancias.sum() / perdidas.sum())


def treynor_ratio(r, r_mercado, rf=0.04):
    beta = calcular_capm(r, r_mercado, rf/252)["beta"]
    if beta == 0: return 0.0
    return float((rendimiento_anualizado(r) - rf) / beta)


def max_drawdown(precios):
    roll_max = precios.cummax()
    return float(((precios - roll_max) / roll_max).min())


def serie_drawdown(precios):
    roll_max = precios.cummax()
    return (precios - roll_max) / roll_max


def rendimiento_acumulado(precios, base=100):
    return precios / precios.iloc[0] * base


def alpha_jensen(r_activo, r_mercado, rf_serie):
    ex_act = r_activo  - rf_serie
    ex_mer = r_mercado - rf_serie
    slope, intercept, _, _, _ = linregress(ex_mer, ex_act)
    return {
        "alpha_diario":  float(intercept),
        "alpha_anual":   float(intercept * 252),
        "beta":          float(slope),
        "significativo": abs(intercept * 252) > 0.01,
    }


def tracking_error(r_portafolio, r_benchmark):
    return float((r_portafolio - r_benchmark).std() * np.sqrt(252))


def information_ratio(r_portafolio, r_benchmark):
    exceso = r_portafolio - r_benchmark
    te     = tracking_error(r_portafolio, r_benchmark)
    if te == 0: return 0.0
    return float(exceso.mean() * 252 / te)


def tabla_desempeno(r_portafolio, r_benchmark, precios_portafolio,
                    rf=0.04, rf_serie=None):
    if rf_serie is None:
        rf_serie = pd.Series(rf / 252, index=r_portafolio.index)
    alpha = alpha_jensen(r_portafolio, r_benchmark, rf_serie)
    return {
        "Rendimiento Acumulado (%)":  float(
            (precios_portafolio.iloc[-1]/precios_portafolio.iloc[0]-1)*100),
        "Rendimiento Anualizado (%)": float(rendimiento_anualizado(r_portafolio)*100),
        "Volatilidad Anualizada (%)": float(volatilidad_anualizada(r_portafolio)*100),
        "Sharpe":                     sharpe_ratio(r_portafolio, rf),
        "Sortino":                    sortino_ratio(r_portafolio, rf),
        "Máximo Drawdown (%)":        float(max_drawdown(precios_portafolio)*100),
        "Alpha de Jensen (anual)":    alpha["alpha_anual"],
        "Beta":                       alpha["beta"],
        "Tracking Error (%)":         float(tracking_error(r_portafolio, r_benchmark)*100),
        "Information Ratio":          information_ratio(r_portafolio, r_benchmark),
    }


def interpretar_benchmark(r_portafolio: pd.Series,
                            r_benchmark:  pd.Series,
                            precios_portafolio: pd.Series,
                            rf: float = 0.04,
                            nombre_portafolio: str = "Portafolio",
                            nombre_benchmark:  str = "Benchmark") -> str:
    """Texto para el panel Macro/Benchmark (Módulo 8)."""
    lim = limpiar_benchmark(r_portafolio, r_benchmark, precios_portafolio)
    rp  = lim["r_portafolio"]
    rb  = lim["r_benchmark"]
    pp  = lim.get("precios_portafolio", precios_portafolio)

    met     = tabla_desempeno(rp, rb, pp, rf)
    rf_s    = pd.Series(rf/252, index=rp.index)
    alpha   = alpha_jensen(rp, rb, rf_s)

    ret_p  = met["Rendimiento Anualizado (%)"]
    ret_b  = rendimiento_anualizado(rb) * 100
    sharpe = met["Sharpe"]
    mdd    = met["Máximo Drawdown (%)"]
    te     = met["Tracking Error (%)"]
    ir     = met["Information Ratio"]
    alp    = alpha["alpha_anual"] * 100

    txt_vs = (
        f"✅ {nombre_portafolio} **superó** al {nombre_benchmark} "
        f"({ret_p:.2f}% vs {ret_b:.2f}% anualizado)."
        if ret_p > ret_b else
        f"⚠️ {nombre_portafolio} **quedó por debajo** del {nombre_benchmark} "
        f"({ret_p:.2f}% vs {ret_b:.2f}% anualizado)."
    )

    txt_alpha = (
        f"✅ Alpha anual: {alp:.2f}% — positivo y significativo. "
        "El gestor generó valor más allá del riesgo sistemático."
        if alp > 1 and alpha["significativo"] else
        f"⚠️ Alpha anual: {alp:.2f}% — negativo y significativo. "
        "El portafolio destruyó valor ajustado por riesgo."
        if alp < -1 and alpha["significativo"] else
        f"ℹ️ Alpha anual: {alp:.2f}% — no significativo. "
        "Retorno consistente con el riesgo sistemático asumido."
    )

    txt_sharpe = (
        f"Sharpe: {sharpe:.3f} — " +
        ("excelente (>1)."          if sharpe > 1.0 else
         "bueno (0.5–1)."           if sharpe > 0.5 else
         "moderado (0–0.5)."        if sharpe > 0 else
         "negativo — bajo la tasa libre de riesgo.")
    )

    txt_te = (
        f"Tracking Error: {te:.2f}% | IR: {ir:.3f} — " +
        ("gestión activa efectiva (IR>0.5)."         if ir > 0.5 else
         "IR moderado (0–0.5)."                      if ir > 0 else
         "gestión activa no generó exceso (IR<0).")
    )

    txt_mdd = (
        f"Máximo Drawdown: {mdd:.2f}% — " +
        ("controlado (<10%)."         if abs(mdd) < 10 else
         "moderado (10–20%)."         if abs(mdd) < 20 else
         "severo (>20%) — revisar gestión de riesgo.")
    )

    adv = "\n".join(lim["advertencias"]) or "Ninguna."

    return (
        f"### 🌐 Desempeño vs Benchmark — {nombre_portafolio}\n\n"
        f"{txt_vs}\n\n**{txt_alpha}**\n\n"
        f"**Métricas:**\n"
        f"  • {txt_sharpe}\n"
        f"  • Sortino: {met['Sortino']:.3f}\n"
        f"  • {txt_mdd}\n\n"
        f"**Tracking:**\n  • {txt_te}\n\n"
        "**Tabla resumen:**\n"
        + "\n".join(
            f"  • {k}: {v:.4f}" if isinstance(v, float) else f"  • {k}: {v}"
            for k, v in met.items()
        ) +
        f"\n\n**Advertencias:** {adv}"
    )