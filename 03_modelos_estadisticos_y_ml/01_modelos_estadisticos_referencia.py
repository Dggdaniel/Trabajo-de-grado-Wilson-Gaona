#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01. Modelos Estadísticos Tradicionales de Referencia (Con y Sin Dominios)
=========================================================================
Estima sobre la muestra completa de la ECV 2024 (N = 178 511):
  1. Logit Ordenado (OrderedModel de statsmodels, no ponderado por limitación
     de la librería, con errores estándar corregidos por conglomerados a nivel
     de hogar): sin satisfacciones de dominio y con satisfacciones de dominio
     (salud y ocupación).
  2. Regresión WLS ponderada por factores de expansión (FEX_C) con errores
     estándar por conglomerados de hogar sobre el índice afectivo de 3 ítems:
     sin satisfacciones de dominio y con satisfacciones de dominio.

Nota metodológica:
  - El ingreso entra como logaritmo lineal (ingreso_total_log), no como B-splines.
  - Se recuperan los 712 registros con valor 0 en satisfaccion_vida (escala 0-10).
"""

import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings('ignore')

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
_cand_1 = os.path.abspath(os.path.join(RUTA_BASE, '..'))
_cand_2 = os.path.abspath(os.path.join(RUTA_BASE, '..', '..'))
RUTA_DATOS = _cand_1 if os.path.exists(os.path.join(_cand_1, 'base_final_embedings.csv')) else _cand_2

print('=== MODELOS ESTADÍSTICOS TRADICIONALES DE REFERENCIA (CON Y SIN DOMINIOS) ===')
print('1. Cargando microdatos depurados de la ECV 2024...')

df = pd.read_excel(os.path.join(RUTA_DATOS, 'validacion_final.xlsx'))
if 'satisfaccion_trabajo' in df.columns and 'satisfaccion_ocupacion' not in df.columns:
    df['satisfaccion_ocupacion'] = df['satisfaccion_trabajo']

base_raw = pd.read_csv(
    os.path.join(RUTA_DATOS, 'base_final_embedings.csv'),
    usecols=['DIRECTORIO', 'SECUENCIA_P', 'ORDEN', 'felicidad_ayer', 'preocupacion_ayer_inv', 'tristeza_ayer_inv']
)
assert len(df) == len(base_raw), f'Desalineación de filas: validacion_final={len(df)} vs base_raw={len(base_raw)}'

# Recuperación del valor 0 en satisfaccion_vida (escala 0-10 de la ECV 2024)
n_na_sv = int(df['satisfaccion_vida'].isna().sum())
if n_na_sv > 0:
    df['satisfaccion_vida'] = df['satisfaccion_vida'].fillna(0)
    print(f'  - Recuperados {n_na_sv:,} registros con valor 0 en satisfaccion_vida (escala 0-10).')

# Llave de conglomerado de hogar
df['cluster_hogar'] = base_raw['DIRECTORIO'].astype(str) + '_' + base_raw['SECUENCIA_P'].astype(str)

# Índice puramente afectivo de 3 ítems (Kahneman & Deaton, 2010)
df['bienestar_experiencial'] = (
    base_raw['felicidad_ayer'] + base_raw['preocupacion_ayer_inv'] + base_raw['tristeza_ayer_inv']
) / 3.0

# Especificación base (sin satisfacciones de dominio)
cols_sin_dominios = [
    'ingreso_total_log', 'sexo_nacimiento', 'grupo_edad',
    'nivel_educativo_alcanzado', 'estado_conyugal', 'P1_DEPARTAMENTO'
]

# Especificación completa (con satisfacciones de dominio: salud y ocupación)
cols_con_dominios = cols_sin_dominios + ['satisfaccion_salud', 'satisfaccion_ocupacion']

# Garantizar categoría explícita 'Sin información' en nivel educativo (evita perder filas)
if 'nivel_educativo_alcanzado' in df.columns:
    df['nivel_educativo_alcanzado'] = df['nivel_educativo_alcanzado'].fillna('Sin información').astype(str)

# Verificar completitud muestral (solo sobre dependientes y ponderador)
df_eval = df.dropna(subset=['satisfaccion_vida', 'bienestar_experiencial', 'FEX_C']).copy()
print(f'  - Muestra analítica completa: N = {len(df_eval):,} personas en {df_eval["cluster_hogar"].nunique():,} hogares.')

pesos = df_eval['FEX_C']
y_eval = df_eval['satisfaccion_vida'].astype(int)
y_exp = df_eval['bienestar_experiencial'].astype(float)

def formatear_tabla(res, es_logit=False):
    """Extrae tabla de coeficientes con rótulos uniformes ('EE (conglomerado)')."""
    df_tab = pd.DataFrame({
        'Variable': res.params.index,
        'Coeficiente': res.params.values,
        'EE (conglomerado)': res.bse.values,
        'Est. z' if es_logit else 'Est. t': res.tvalues.values,
        'p-valor': res.pvalues.values,
        'IC_95_Inf': res.conf_int().iloc[:, 0].values,
        'IC_95_Sup': res.conf_int().iloc[:, 1].values,
    })
    return df_tab

# Matrices de diseño (con ingreso logarítmico lineal)
X_sin = pd.get_dummies(df_eval[cols_sin_dominios], drop_first=True, dtype=float)
X_con = pd.get_dummies(df_eval[cols_con_dominios], drop_first=True, dtype=float)

# Identificar categorías base (las omitidas por drop_first=True)
cat_cols = ['sexo_nacimiento', 'grupo_edad', 'nivel_educativo_alcanzado', 'estado_conyugal', 'P1_DEPARTAMENTO']
bases_ref = {c: sorted(df_eval[c].dropna().astype(str).unique())[0] for c in cat_cols}
print(f'  - Categorías base (referencia): {bases_ref}')

print('\n' + '=' * 75)
print('1. ESTIMACIÓN LOGIT ORDENADO (SIN DOMINIOS VS. CON DOMINIOS)')
print('Nota: OrderedModel de statsmodels no admite pesos; se estima sin ponderar')
print('      con errores estándar corregidos por conglomerados de hogar.')
print('=' * 75)

# 1A. Logit sin dominios
print(f'-> Ajustando Logit sin dominios (p = {X_sin.shape[1]})...')
mod_logit_sin = OrderedModel(y_eval, X_sin, distr='logit')
res_logit_sin = mod_logit_sin.fit(
    method='bfgs', maxiter=1000, cov_type='cluster', cov_kwds={'groups': df_eval['cluster_hogar']}, disp=False
)
print(f'   Convergencia BFGS (sin dominios): {res_logit_sin.mle_retvals.get("converged", "N/A")}')
pseudo_r2_sin = 1.0 - (res_logit_sin.llf / res_logit_sin.llnull)
print(f'   Ingreso total log (sin dominios): beta = {res_logit_sin.params["ingreso_total_log"]:.4f}, '
      f'EE = {res_logit_sin.bse["ingreso_total_log"]:.4f}, '
      f'p = {res_logit_sin.pvalues["ingreso_total_log"]:.4e}, Pseudo R2 = {pseudo_r2_sin:.4f}')

# 1B. Logit con dominios
print(f'-> Ajustando Logit con dominios: salud y ocupación (p = {X_con.shape[1]})...')
mod_logit_con = OrderedModel(y_eval, X_con, distr='logit')
res_logit_con = mod_logit_con.fit(
    method='bfgs', maxiter=1000, cov_type='cluster', cov_kwds={'groups': df_eval['cluster_hogar']}, disp=False
)
print(f'   Convergencia BFGS (con dominios): {res_logit_con.mle_retvals.get("converged", "N/A")}')
pseudo_r2_con = 1.0 - (res_logit_con.llf / res_logit_con.llnull)
print(f'   Ingreso total log (con dominios): beta = {res_logit_con.params["ingreso_total_log"]:.4f}, '
      f'EE = {res_logit_con.bse["ingreso_total_log"]:.4f}, '
      f'p = {res_logit_con.pvalues["ingreso_total_log"]:.4f}, Pseudo R2 = {pseudo_r2_con:.4f}')
print(f'   Satisfacción salud:     beta = {res_logit_con.params["satisfaccion_salud"]:.4f}, '
      f'EE = {res_logit_con.bse["satisfaccion_salud"]:.4f}')
print(f'   Satisfacción ocupación: beta = {res_logit_con.params["satisfaccion_ocupacion"]:.4f}, '
      f'EE = {res_logit_con.bse["satisfaccion_ocupacion"]:.4f}')

print('\n' + '=' * 75)
print('2. ESTIMACIÓN WLS PONDERADA (FEX_C + CLÚSTER HOGAR): SIN VS. CON DOMINIOS')
print('=' * 75)

# 2A. WLS sin dominios
X_wls_sin = sm.add_constant(X_sin)
mod_wls_sin = sm.WLS(y_exp, X_wls_sin, weights=pesos)
res_wls_sin = mod_wls_sin.fit(cov_type='cluster', cov_kwds={'groups': df_eval['cluster_hogar']})
print(f'-> WLS sin dominios (p = {X_wls_sin.shape[1] - 1}):')
print(f'   Ingreso total log: beta = {res_wls_sin.params["ingreso_total_log"]:.4f}, '
      f'EE = {res_wls_sin.bse["ingreso_total_log"]:.4f}, '
      f'p = {res_wls_sin.pvalues["ingreso_total_log"]:.4e}, '
      f'R2 = {res_wls_sin.rsquared:.4f}, R2_adj = {res_wls_sin.rsquared_adj:.4f}')

# 2B. WLS con dominios
X_wls_con = sm.add_constant(X_con)
mod_wls_con = sm.WLS(y_exp, X_wls_con, weights=pesos)
res_wls_con = mod_wls_con.fit(cov_type='cluster', cov_kwds={'groups': df_eval['cluster_hogar']})
print(f'-> WLS con dominios (p = {X_wls_con.shape[1] - 1}):')
print(f'   Ingreso total log: beta = {res_wls_con.params["ingreso_total_log"]:.4f}, '
      f'EE = {res_wls_con.bse["ingreso_total_log"]:.4f}, '
      f'p = {res_wls_con.pvalues["ingreso_total_log"]:.4e}, '
      f'R2 = {res_wls_con.rsquared:.4f}, R2_adj = {res_wls_con.rsquared_adj:.4f}')

# Resumen de medidas de ajuste (para notas de los Cuadros 2 y 3)
resumen_ajuste = pd.DataFrame([
    {
        'Modelo': 'Logit Ordenado (Sin dominios)',
        'N': int(len(df_eval)),
        'Hogares': int(df_eval['cluster_hogar'].nunique()),
        'Ponderado': 'No (OrderedModel)',
        'p_regresores': int(X_sin.shape[1]),
        'Log_Likelihood': res_logit_sin.llf,
        'Pseudo_R2_McFadden': pseudo_r2_sin,
        'R2_WLS': np.nan,
        'R2_Ajustado': np.nan,
        'Beta_Ingreso': res_logit_sin.params['ingreso_total_log'],
        'EE_Ingreso': res_logit_sin.bse['ingreso_total_log'],
        'P_Ingreso': res_logit_sin.pvalues['ingreso_total_log'],
    },
    {
        'Modelo': 'Logit Ordenado (Con dominios)',
        'N': int(len(df_eval)),
        'Hogares': int(df_eval['cluster_hogar'].nunique()),
        'Ponderado': 'No (OrderedModel)',
        'p_regresores': int(X_con.shape[1]),
        'Log_Likelihood': res_logit_con.llf,
        'Pseudo_R2_McFadden': pseudo_r2_con,
        'R2_WLS': np.nan,
        'R2_Ajustado': np.nan,
        'Beta_Ingreso': res_logit_con.params['ingreso_total_log'],
        'EE_Ingreso': res_logit_con.bse['ingreso_total_log'],
        'P_Ingreso': res_logit_con.pvalues['ingreso_total_log'],
    },
    {
        'Modelo': 'WLS Experiencial (Sin dominios)',
        'N': int(len(df_eval)),
        'Hogares': int(df_eval['cluster_hogar'].nunique()),
        'Ponderado': 'Sí (FEX_C)',
        'p_regresores': int(X_wls_sin.shape[1] - 1),
        'Log_Likelihood': res_wls_sin.llf,
        'Pseudo_R2_McFadden': np.nan,
        'R2_WLS': res_wls_sin.rsquared,
        'R2_Ajustado': res_wls_sin.rsquared_adj,
        'Beta_Ingreso': res_wls_sin.params['ingreso_total_log'],
        'EE_Ingreso': res_wls_sin.bse['ingreso_total_log'],
        'P_Ingreso': res_wls_sin.pvalues['ingreso_total_log'],
    },
    {
        'Modelo': 'WLS Experiencial (Con dominios)',
        'N': int(len(df_eval)),
        'Hogares': int(df_eval['cluster_hogar'].nunique()),
        'Ponderado': 'Sí (FEX_C)',
        'p_regresores': int(X_wls_con.shape[1] - 1),
        'Log_Likelihood': res_wls_con.llf,
        'Pseudo_R2_McFadden': np.nan,
        'R2_WLS': res_wls_con.rsquared,
        'R2_Ajustado': res_wls_con.rsquared_adj,
        'Beta_Ingreso': res_wls_con.params['ingreso_total_log'],
        'EE_Ingreso': res_wls_con.bse['ingreso_total_log'],
        'P_Ingreso': res_wls_con.pvalues['ingreso_total_log'],
    },
])

# Exportar tablas a Excel
excel_path = os.path.join(RUTA_DATOS, 'resultados_modelos_tradicionales_completos.xlsx')
with pd.ExcelWriter(excel_path) as writer:
    resumen_ajuste.to_excel(writer, sheet_name='Resumen_Ajuste', index=False)
    formatear_tabla(res_logit_con, es_logit=True).to_excel(writer, sheet_name='Logit_Con_Dominios', index=False)
    formatear_tabla(res_logit_sin, es_logit=True).to_excel(writer, sheet_name='Logit_Sin_Dominios', index=False)
    formatear_tabla(res_wls_con, es_logit=False).to_excel(writer, sheet_name='WLS_Con_Dominios', index=False)
    formatear_tabla(res_wls_sin, es_logit=False).to_excel(writer, sheet_name='WLS_Sin_Dominios', index=False)

print(f'\n¡Comparaciones econométricas guardadas exitosamente en: {excel_path}!')
