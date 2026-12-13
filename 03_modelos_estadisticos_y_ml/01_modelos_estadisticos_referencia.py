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
import sys
import argparse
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

parser = argparse.ArgumentParser(description='Modelos estadísticos de referencia y descriptivos.')
parser.add_argument(
    '--solo-descriptivos',
    action='store_true',
    help='Calcula y exporta las estadísticas descriptivas de la muestra final sin estimar los modelos.'
)
args, _ = parser.parse_known_args()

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
    'nivel_educativo_alcanzado', 'en_pareja', 'P1_DEPARTAMENTO'
]

# Especificación completa (con satisfacciones de dominio: salud y ocupación)
cols_con_dominios = cols_sin_dominios + ['satisfaccion_salud', 'satisfaccion_ocupacion']

# Garantizar categoría explícita 'Sin información' en nivel educativo (evita perder filas)
if 'nivel_educativo_alcanzado' in df.columns:
    df['nivel_educativo_alcanzado'] = df['nivel_educativo_alcanzado'].fillna('Sin información').astype(str)

# Verificar completitud muestral (solo sobre dependientes y ponderador)
df_eval = df.dropna(subset=['satisfaccion_vida', 'bienestar_experiencial', 'FEX_C']).copy()
print(f'  - Muestra analítica completa: N = {len(df_eval):,} personas en {df_eval["cluster_hogar"].nunique():,} hogares.')

def calcular_descriptivos(df_muestra, ruta_salida):
    """Calcula y exporta estadísticas descriptivas (sin ponderar y ponderadas por FEX_C)."""
    n_filas = int(len(df_muestra))
    n_directorio = int(df_muestra['cluster_hogar'].astype(str).str.split('_').str[0].nunique())
    n_hogares = int(df_muestra['cluster_hogar'].nunique())
    prom_dir = n_filas / n_directorio
    prom_hog = n_filas / n_hogares

    print('\n=== VERIFICACIÓN DE MUESTRA PARA DESCRIPTIVOS ===')
    print(f'  - Filas (personas):                     {n_filas:,}')
    print(f'  - Hogares únicos (cluster_hogar):       {n_hogares:,} (promedio {prom_hog:.6f} personas/hogar)')
    print(f'  - Viviendas únicas (DIRECTORIO):        {n_directorio:,} (promedio {prom_dir:.6f} personas/DIRECTORIO)')

    if n_filas != 178511 or n_hogares != 85384:
        raise ValueError(
            f'La muestra no coincide con 178,511 personas y 85,384 hogares '
            f'(obtenido: {n_filas:,} personas y {n_hogares:,} hogares).'
        )

    # 1. Variables continuas
    vars_continuas = [
        ('satisfaccion_vida', 'Bienestar evaluativo (satisfacción con la vida, 0-10)'),
        ('bienestar_experiencial', 'Bienestar experiencial (índice afectivo 3 ítems, 0-10)'),
        ('ingreso_total_log', 'Logaritmo del ingreso total del hogar'),
        ('satisfaccion_salud', 'Satisfacción con la salud (0-10)'),
        ('satisfaccion_ocupacion', 'Satisfacción con la ocupación (0-10)'),
    ]

    filas_cont = []
    for col, etiqueta in vars_continuas:
        sub = df_muestra[[col, 'FEX_C']].dropna()
        x = sub[col].astype(float).to_numpy()
        w = sub['FEX_C'].astype(float).to_numpy()

        n_val = int(len(x))
        media_sin = float(np.mean(x))
        de_sin = float(np.std(x, ddof=1))
        min_val = float(np.min(x))
        max_val = float(np.max(x))

        w_sum = float(np.sum(w))
        media_pond = float(np.sum(w * x) / w_sum)
        de_pond = float(np.sqrt(np.sum(w * (x - media_pond) ** 2) / (w_sum - 1.0)))

        filas_cont.append({
            'variable': col,
            'etiqueta': etiqueta,
            'n': n_val,
            'faltantes': int(n_filas - n_val),
            'media_sin_ponderar': media_sin,
            'de_sin_ponderar': de_sin,
            'min': min_val,
            'max': max_val,
            'n_ponderado': w_sum,
            'media_ponderada': media_pond,
            'de_ponderada': de_pond,
        })

    df_cont = pd.DataFrame(filas_cont)

    # 2. Variables categóricas
    etiquetas_educ = {
        '1': 'Ninguno',
        '2': 'Preescolar',
        '3': 'Básica primaria (1.º–5.º)',
        '4': 'Básica secundaria (6.º–9.º)',
        '5': 'Media (10.º–13.º)',
        '6': 'Técnico sin título',
        '7': 'Técnico con título',
        '8': 'Tecnológico sin título',
        '9': 'Tecnológico con título',
        '10': 'Universitario sin título',
        '11': 'Universitario con título',
        '12': 'Posgrado sin título',
        '13': 'Posgrado con título',
        'missing': 'Sin información',
        'Sin información': 'Sin información',
    }
    orden_educ = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', 'missing', 'Sin información']
    orden_edad = ['15 a 18 años', '19-26_Joven_Adulto', '27-39_Adulto_Joven', '40-59_Adulto_Medio', '60+_Adulto_Mayor']

    def resumir_categorica(col, etiqueta_var, mapa_etiquetas=None, orden=None):
        sub = df_muestra[[col, 'FEX_C']].copy()
        sub = sub[sub[col].notna()].copy()
        sub[col] = sub[col].astype(str)
        n_total = int(len(sub))
        w_total = float(sub['FEX_C'].sum())

        agrup = sub.groupby(col, sort=False).agg(
            n=('FEX_C', 'size'),
            n_ponderado=('FEX_C', 'sum')
        ).reset_index()

        if orden is not None:
            orden_idx = {k: i for i, k in enumerate(orden)}
            agrup['_ord'] = agrup[col].map(lambda v: orden_idx.get(v, 9999))
            agrup = agrup.sort_values(['_ord', col]).drop(columns=['_ord'])
        else:
            try:
                agrup['_num'] = pd.to_numeric(agrup[col])
                agrup = agrup.sort_values('_num').drop(columns=['_num'])
            except (ValueError, TypeError):
                agrup = agrup.sort_values(col)

        filas = []
        for _, row in agrup.iterrows():
            cod = row[col]
            etiq = mapa_etiquetas.get(cod, cod) if mapa_etiquetas else cod
            n_cat = int(row['n'])
            w_cat = float(row['n_ponderado'])
            filas.append({
                'variable': col,
                'etiqueta_variable': etiqueta_var,
                'codigo': cod,
                'categoria': etiq,
                'n': n_cat,
                'pct_sin_ponderar': 100.0 * n_cat / n_total,
                'n_ponderado': w_cat,
                'pct_ponderado': 100.0 * w_cat / w_total,
                'n_total_variable': n_total,
                'faltantes_variable': int(n_filas - n_total),
            })
        return filas

    filas_cat = []
    filas_cat.extend(resumir_categorica('sexo_nacimiento', 'Sexo'))
    filas_cat.extend(resumir_categorica('grupo_edad', 'Grupo de edad', orden=orden_edad))
    filas_cat.extend(resumir_categorica('estado_conyugal', 'Estado conyugal'))
    filas_cat.extend(resumir_categorica('nivel_educativo_alcanzado', 'Nivel educativo alcanzado', mapa_etiquetas=etiquetas_educ, orden=orden_educ))

    df_cat = pd.DataFrame(filas_cat)
    df_dep = pd.DataFrame(resumir_categorica('P1_DEPARTAMENTO', 'Departamento'))

    path_cont = os.path.join(ruta_salida, 'descriptivos_continuas.csv')
    path_cat = os.path.join(ruta_salida, 'descriptivos_categoricas.csv')
    path_dep = os.path.join(ruta_salida, 'descriptivos_departamento.csv')

    df_cont.to_csv(path_cont, index=False, encoding='utf-8-sig')
    df_cat.to_csv(path_cat, index=False, encoding='utf-8-sig')
    df_dep.to_csv(path_dep, index=False, encoding='utf-8-sig')

    print(f'  - Guardado: {path_cont}')
    print(f'  - Guardado: {path_cat}')
    print(f'  - Guardado: {path_dep}')
    return df_cont, df_cat, df_dep

if args.solo_descriptivos:
    calcular_descriptivos(df_eval, RUTA_DATOS)
    sys.exit(0)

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
df_eval['en_pareja'] = df_eval['estado_conyugal'].isin([1, 2, 6]).astype(int)
X_sin = pd.get_dummies(df_eval[cols_sin_dominios], drop_first=True, dtype=float)
X_con = pd.get_dummies(df_eval[cols_con_dominios], drop_first=True, dtype=float)

# Identificar categorías base (las omitidas por drop_first=True)
cat_cols = ['sexo_nacimiento', 'grupo_edad', 'nivel_educativo_alcanzado', 'P1_DEPARTAMENTO']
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
