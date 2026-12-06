#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01. Auditoría, Depuración y Estadísticos Descriptivos — ECV 2024 (DANE)
=======================================================================
Verifica la integridad de la base unificada de la Encuesta Nacional de Calidad
de Vida (ECV) 2024 (catálogo DANE 861), recupera el valor 0 en la escala 0-10
de satisfacción con la vida (712 observaciones), construye y audita el índice
de bienestar experiencial puramente afectivo de tres ítems (Alfa de Cronbach y
correlaciones) y exporta una tabla de estadísticos descriptivos ponderados.
"""

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
_cand_1 = os.path.abspath(os.path.join(RUTA_BASE, '..'))
_cand_2 = os.path.abspath(os.path.join(RUTA_BASE, '..', '..'))
RUTA_DATOS = _cand_1 if os.path.exists(os.path.join(_cand_1, 'base_final_embedings.csv')) else _cand_2

print('=== 01_CONSOLIDACION_Y_DEPURACION_ECV2024.PY ===')
print('1. Cargando microdatos unificados de la Encuesta de Calidad de Vida (ECV 2024)...')

csv_file = os.path.join(RUTA_DATOS, 'base_final_embedings.csv')
xlsx_file = os.path.join(RUTA_DATOS, 'validacion_final.xlsx')

if os.path.exists(csv_file):
    cols_necesarias = [
        'DIRECTORIO', 'SECUENCIA_P', 'ORDEN', 'FEX_C',
        'satisfaccion_vida', 'felicidad_ayer', 'preocupacion_ayer',
        'tristeza_ayer', 'preocupacion_ayer_inv', 'tristeza_ayer_inv',
        'ingreso_total_log', 'satisfaccion_salud', 'satisfaccion_trabajo',
        'sexo_nacimiento', 'grupo_edad'
    ]
    base_unificada = pd.read_csv(csv_file, usecols=lambda c: c in cols_necesarias)
elif os.path.exists(xlsx_file):
    base_unificada = pd.read_excel(xlsx_file)
else:
    print(f'Error: No se encuentra base_final_embedings.csv ni validacion_final.xlsx en {RUTA_DATOS}')
    raise SystemExit(1)

print(f'  - Microdatos cargados exitosamente: {len(base_unificada):,} observaciones.')

# Recuperación del valor 0 en satisfaccion_vida (escala oficial 0-10 del DANE)
n_ceros_recuperados = int(base_unificada['satisfaccion_vida'].isna().sum())
if n_ceros_recuperados > 0:
    base_unificada['satisfaccion_vida'] = base_unificada['satisfaccion_vida'].fillna(0.0)
    print(f'  - Recuperados {n_ceros_recuperados:,} registros con valor 0 en satisfaccion_vida (escala 0-10).')

print('2. Verificando llaves de agregación por clúster de hogar (DIRECTORIO + SECUENCIA_P) y persona (ORDEN)...')
if 'DIRECTORIO' in base_unificada.columns and 'SECUENCIA_P' in base_unificada.columns:
    hogar_id = base_unificada['DIRECTORIO'].astype(str) + '_' + base_unificada['SECUENCIA_P'].astype(str)
    n_hogares = hogar_id.nunique()
    print(f'  - Total de clústeres de hogar identificados: {n_hogares:,} hogares.')
    print(f'  - Promedio de personas por hogar: {len(base_unificada) / n_hogares:.2f}')
if all(c in base_unificada.columns for c in ['DIRECTORIO', 'SECUENCIA_P', 'ORDEN']):
    llave_persona = (
        base_unificada['DIRECTORIO'].astype(str) + '_' +
        base_unificada['SECUENCIA_P'].astype(str) + '_' +
        base_unificada['ORDEN'].astype(str)
    )
    print(f'  - Llaves únicas de persona (DIRECTORIO_SECUENCIA_P_ORDEN): {llave_persona.nunique():,}')

print('3. Construcción y auditoría psicométrica del índice de Bienestar Experiencial (3 ítems afectivos)...')
if all(c in base_unificada.columns for c in ['felicidad_ayer', 'preocupacion_ayer_inv', 'tristeza_ayer_inv']):
    preocupacion_inv = base_unificada['preocupacion_ayer_inv']
    tristeza_inv = base_unificada['tristeza_ayer_inv']
elif all(c in base_unificada.columns for c in ['felicidad_ayer', 'preocupacion_ayer', 'tristeza_ayer']):
    preocupacion_inv = 10.0 - base_unificada['preocupacion_ayer']
    tristeza_inv = 10.0 - base_unificada['tristeza_ayer']
else:
    raise KeyError('No se encontraron los tres ítems afectivos en la base.')

base_unificada['afecto_puro'] = (
    base_unificada['felicidad_ayer'] + preocupacion_inv + tristeza_inv
) / 3.0

df_items = pd.DataFrame({
    'felicidad': base_unificada['felicidad_ayer'],
    'no_preocupacion': preocupacion_inv,
    'no_tristeza': tristeza_inv
})
k = df_items.shape[1]
var_items = df_items.var(axis=0, ddof=1).sum()
var_total = df_items.sum(axis=1).var(ddof=1)
cronbach_alpha = (k / (k - 1.0)) * (1.0 - (var_items / var_total))

corr_spearman = base_unificada[['afecto_puro', 'satisfaccion_vida']].corr(method='spearman').iloc[0, 1]
corr_pearson = base_unificada[['afecto_puro', 'satisfaccion_vida']].corr(method='pearson').iloc[0, 1]

print(f'  - Consistencia Interna (Alfa de Cronbach, 3 ítems): {cronbach_alpha:.4f}')
print(f'  - Correlación con Satisfacción con la Vida: Pearson = {corr_pearson:.4f}, Spearman = {corr_spearman:.4f}')

print('\n4. Estadísticos descriptivos (sin ponderar y ponderados por FEX_C):')
w = base_unificada['FEX_C'].values if 'FEX_C' in base_unificada.columns else np.ones(len(base_unificada))
desc_rows = []
for col, nombre in [
    ('satisfaccion_vida', 'Bienestar evaluativo (satisfacción con la vida, 0-10)'),
    ('afecto_puro', 'Bienestar experiencial (índice afectivo 3 ítems, 0-10)'),
    ('ingreso_total_log', 'Logaritmo del ingreso total del hogar'),
    ('satisfaccion_salud', 'Satisfacción con la salud (0-10)'),
    ('satisfaccion_trabajo', 'Satisfacción con la ocupación (0-10)')
]:
    if col in base_unificada.columns:
        vals = base_unificada[col].astype(float)
        mask = vals.notna()
        v = vals[mask].values
        wm = w[mask]
        media_p = np.average(v, weights=wm)
        de_p = np.sqrt(np.average((v - media_p) ** 2, weights=wm))
        desc_rows.append({
            'Variable': nombre,
            'N': int(mask.sum()),
            'Media_Sin_Ponderar': round(float(np.mean(v)), 3),
            'DE_Sin_Ponderar': round(float(np.std(v, ddof=1)), 3),
            'Media_Ponderada': round(float(media_p), 3),
            'DE_Ponderada': round(float(de_p), 3),
            'Mediana': round(float(np.median(v)), 3),
            'Min': round(float(np.min(v)), 3),
            'Max': round(float(np.max(v)), 3),
        })

df_desc = pd.DataFrame(desc_rows)
print(df_desc.to_string(index=False))

out_desc = os.path.join(RUTA_DATOS, 'estadisticos_descriptivos_ecv2024.xlsx')
df_desc.to_excel(out_desc, index=False)
print(f'\n¡Auditoría y estadísticos descriptivos guardados en: {out_desc}!')
