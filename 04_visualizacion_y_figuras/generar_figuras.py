#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script Maestro de Generación de Figuras Oficiales de la Tesis (Figuras 1 a 7)
=============================================================================
Título: Modelación del Bienestar Subjetivo en Colombia: Comparación entre
        Métodos Econométricos, Aprendizaje Automático y Embeddings de Modelos
        de Lenguaje.
Autor:  Wilson Daniel Gaona Guacaneme
Programa: Maestría en Estadística Aplicada — Universidad Santo Tomás

Figuras Oficiales Generadas:
----------------------------
1. Figura 1: Distribución del Bienestar Experiencial (índice afectivo de 3 ítems, 0-10).
2. Figura 2: Distribución del Bienestar Evaluativo (satisfacción con la vida, 0-10).
3. Figura 3: Distribución del Bienestar Experiencial por Quintiles de Ingreso del Hogar.
4. Figura 4: Distribución del Bienestar Evaluativo por Quintiles de Ingreso del Hogar.
5. Figura 5: Ajuste LOWESS no paramétrico (sin ponderar, muestra aleatoria simple de
             5 000 hogares) entre Log-Ingreso y Bienestar Evaluativo con IC 95 %
             obtenido por Cluster Bootstrap a nivel de hogar (B = 200).
6. Figura 6: Ajuste LOWESS no paramétrico (sin ponderar, muestra aleatoria simple de
             5 000 hogares) entre Log-Ingreso y Bienestar Experiencial (3 ítems) con
             IC 95 % obtenido por Cluster Bootstrap a nivel de hogar (B = 200).
7. Figura 7: Comparación del Coeficiente de Determinación (R2 ± 1 DE) de las 15
             especificaciones del Cuadro 5, leídas directamente desde el archivo
             resultados_group_kfold_y_holdout.xlsx generado por 02_evaluacion_group_kfold.py.

Formatos de Salida:
-------------------
Exporta cada figura en formato vectorial PDF (.pdf, recomendado para LaTeX) y
PNG de alta resolución (.png, 300 DPI).
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from joblib import Parallel, delayed

# -----------------------------------------------------------------------------
# 1. LOCALIZACIÓN PORTÁTIL DE RUTAS
# -----------------------------------------------------------------------------
def obtener_rutas():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    posibles_bases = [
        os.path.abspath(os.path.join(script_dir, '..', '..')),
        os.path.abspath(os.path.join(script_dir, '..')),
        script_dir,
    ]

    ruta_datos = posibles_bases[0]
    for p in posibles_bases:
        if os.path.exists(os.path.join(p, 'base_final_embedings.csv')):
            ruta_datos = p
            break

    out_dir = os.path.join(ruta_datos, 'imagenes_tesis_final')
    os.makedirs(out_dir, exist_ok=True)
    return ruta_datos, out_dir

# -----------------------------------------------------------------------------
# 2. ESTILO EDITORIAL ACADÉMICO
# -----------------------------------------------------------------------------
COLOR_AZUL_OSCURO = '#1b4965'
COLOR_AZUL_MEDIO  = '#4682b4'
COLOR_BANDA_IC    = '#4682b4'
COLOR_OBSERVA     = '#5c80a8'
COLOR_MEDIA       = '#d95f02'
COLOR_GRID        = '#a0a0a0'

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9.5
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def guardar_figura(fig, out_dir, base_name):
    """Guarda en PDF vectorial y PNG (300 DPI)."""
    pdf_path = os.path.join(out_dir, f'{base_name}.pdf')
    png_path = os.path.join(out_dir, f'{base_name}.png')
    fig.savefig(pdf_path, bbox_inches='tight')
    fig.savefig(png_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'  [OK] Guardada: {base_name} (.pdf y .png)')

# -----------------------------------------------------------------------------
# 3. CARGA DE MICRODATOS (ÍNDICE AFECTIVO DE 3 ÍTEMS Y RECUPERACIÓN DE CEROS)
# -----------------------------------------------------------------------------
def cargar_datos(ruta_datos):
    csv_path = os.path.join(ruta_datos, 'base_final_embedings.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'No se encontró base_final_embedings.csv en {ruta_datos}')

    cols = [
        'DIRECTORIO', 'SECUENCIA_P', 'ORDEN', 'FEX_C',
        'ingreso_total_log', 'satisfaccion_vida',
        'felicidad_ayer', 'preocupacion_ayer_inv', 'tristeza_ayer_inv'
    ]
    print(f'Cargando microdatos desde: {csv_path}...')
    df = pd.read_csv(csv_path, usecols=cols)

    # Recuperación del valor 0 en satisfaccion_vida (712 observaciones en escala 0-10)
    n_ceros = int(df['satisfaccion_vida'].isna().sum())
    if n_ceros > 0:
        df['satisfaccion_vida'] = df['satisfaccion_vida'].fillna(0.0)
        print(f'  - Recuperados {n_ceros:,} registros con valor 0 en satisfaccion_vida (escala 0-10).')

    # Construcción exacta del índice afectivo puro de 3 ítems (consistente con los modelos)
    df['afecto_puro'] = (
        df['felicidad_ayer'] + df['preocupacion_ayer_inv'] + df['tristeza_ayer_inv']
    ) / 3.0
    df['afecto_puro_entero'] = df['afecto_puro'].round(0)

    # Llave de conglomerado de hogar
    df['hogar_id'] = df['DIRECTORIO'].astype(str) + '_' + df['SECUENCIA_P'].astype(str)

    # Quintiles de ingreso del hogar
    df['quintil_ingreso'] = pd.qcut(df['ingreso_total_log'], q=5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])

    # Muestra con ingreso positivo (ln(Ingreso) > 8.0) para el ajuste no paramétrico LOWESS
    df_clean = df[
        (df['ingreso_total_log'] > 8.0)
        & df['satisfaccion_vida'].notna()
        & df['afecto_puro'].notna()
    ].copy()

    print(f'Datos cargados: {len(df):,} registros totales ({df["hogar_id"].nunique():,} hogares).')
    print(f'Muestra para LOWESS con ln(Ingreso) > 8.0: {len(df_clean):,} registros ({df_clean["hogar_id"].nunique():,} hogares).')
    return df, df_clean

# -----------------------------------------------------------------------------
# 4. GENERADORES DE FIGURAS (1 A 7)
# -----------------------------------------------------------------------------

def generar_figura_1(df, out_dir):
    """Figura 1: Distribución del Bienestar Experiencial (índice afectivo de 3 ítems)."""
    print('Generando Figura 1: Distribución del bienestar experiencial (3 ítems)...')
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)

    conteos = df['afecto_puro_entero'].dropna().value_counts().sort_index()
    x_vals = np.arange(0, 11)
    y_vals = [conteos.get(i, 0) for i in x_vals]

    ax.bar(x_vals, y_vals, color=COLOR_AZUL_OSCURO, edgecolor='#ffffff', width=0.82, alpha=0.92)

    media = (df['afecto_puro'] * df['FEX_C']).sum() / df['FEX_C'].sum()
    ax.axvline(media, color=COLOR_MEDIA, linestyle='--', linewidth=1.8, label=f'Media ponderada ({media:.2f})')

    ax.set_xlabel('Bienestar Experiencial — Índice Afectivo de 3 Ítems (0–10)', fontweight='bold', labelpad=8)
    ax.set_ylabel('Número de Personas', fontweight='bold', labelpad=8)
    ax.set_xlim(-0.6, 10.6)
    ax.set_xticks(range(0, 11))
    ax.grid(axis='y', linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax.set_facecolor('#ffffff')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', loc='upper left')
    plt.tight_layout()

    guardar_figura(fig, out_dir, 'figura1_distribucion_experiencial')


def generar_figura_2(df, out_dir):
    """Figura 2: Distribución del Bienestar Evaluativo (Satisfacción con la Vida, 0-10)."""
    print('Generando Figura 2: Distribución del bienestar evaluativo...')
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)

    conteos = df['satisfaccion_vida'].dropna().value_counts().sort_index()
    x_vals = np.arange(0, 11)
    y_vals = [conteos.get(i, 0) for i in x_vals]

    ax.bar(x_vals, y_vals, color=COLOR_AZUL_OSCURO, edgecolor='#ffffff', width=0.82, alpha=0.92)

    media = (df['satisfaccion_vida'] * df['FEX_C']).sum() / df['FEX_C'].sum()
    ax.axvline(media, color=COLOR_MEDIA, linestyle='--', linewidth=1.8, label=f'Media ponderada ({media:.2f})')

    ax.set_xlabel('Satisfacción con la Vida (0–10)', fontweight='bold', labelpad=8)
    ax.set_ylabel('Número de Personas', fontweight='bold', labelpad=8)
    ax.set_xlim(-0.6, 10.6)
    ax.set_xticks(range(0, 11))
    ax.grid(axis='y', linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax.set_facecolor('#ffffff')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', loc='upper left')
    plt.tight_layout()

    guardar_figura(fig, out_dir, 'figura2_distribucion_evaluativo')


def generar_figura_3(df, out_dir):
    """Figura 3: Distribución del Bienestar Experiencial por Quintiles de Ingreso."""
    print('Generando Figura 3: Bienestar experiencial por quintiles de ingreso...')
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)

    df_box = df.dropna(subset=['quintil_ingreso', 'afecto_puro'])
    sns.boxplot(
        data=df_box, x='quintil_ingreso', y='afecto_puro',
        color=COLOR_AZUL_MEDIO, width=0.55, fliersize=2.0, linewidth=1.1, ax=ax
    )

    ax.set_xlabel('Quintil de Ingreso del Hogar', fontweight='bold', labelpad=8)
    ax.set_ylabel('Bienestar Experiencial (0–10)', fontweight='bold', labelpad=8)
    ax.set_ylim(-0.2, 10.3)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.grid(axis='y', linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax.set_facecolor('#ffffff')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    guardar_figura(fig, out_dir, 'figura3_experiencial_quintiles')


def generar_figura_4(df, out_dir):
    """Figura 4: Distribución del Bienestar Evaluativo por Quintiles de Ingreso."""
    print('Generando Figura 4: Bienestar evaluativo por quintiles de ingreso...')
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)

    df_box = df.dropna(subset=['quintil_ingreso', 'satisfaccion_vida'])
    sns.boxplot(
        data=df_box, x='quintil_ingreso', y='satisfaccion_vida',
        color=COLOR_AZUL_MEDIO, width=0.55, fliersize=2.0, linewidth=1.1, ax=ax
    )

    ax.set_xlabel('Quintil de Ingreso del Hogar', fontweight='bold', labelpad=8)
    ax.set_ylabel('Satisfacción con la Vida (0–10)', fontweight='bold', labelpad=8)
    ax.set_ylim(-0.2, 10.3)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.grid(axis='y', linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax.set_facecolor('#ffffff')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    guardar_figura(fig, out_dir, 'figura4_evaluativo_quintiles')


def generar_figuras_5_y_6(df_clean, out_dir, bootstrap_b=200):
    """
    Figuras 5 y 6: Curvas LOWESS sin ponderar sobre muestra aleatoria simple de
    5 000 hogares, con bandas de confianza al 95 % por Cluster Bootstrap a nivel
    de hogar (B = 200).
    """
    print(f'\nIniciando ajuste no paramétrico LOWESS y Cluster Bootstrap (B = {bootstrap_b})...')

    hogares_unicos = df_clean['hogar_id'].unique()
    n_hog_muestra = min(5000, len(hogares_unicos))
    np.random.seed(42)
    sample_hogares = np.random.choice(hogares_unicos, size=n_hog_muestra, replace=False)
    sample_df = df_clean[df_clean['hogar_id'].isin(sample_hogares)].copy()
    n_personas_muestra = len(sample_df)
    print(f'  - Muestra aleatoria simple: {n_personas_muestra:,} personas en {n_hog_muestra:,} hogares.')

    x_min = sample_df['ingreso_total_log'].quantile(0.01)
    x_max = sample_df['ingreso_total_log'].quantile(0.99)
    x_grid = np.linspace(x_min, x_max, 120)

    # Ajustes LOWESS sin ponderar
    y_lowess_eval = sm.nonparametric.lowess(
        sample_df['satisfaccion_vida'], sample_df['ingreso_total_log'], xvals=x_grid, frac=0.35
    )
    y_lowess_exp = sm.nonparametric.lowess(
        sample_df['afecto_puro'], sample_df['ingreso_total_log'], xvals=x_grid, frac=0.35
    )

    # Bootstrap por conglomerados a nivel de hogar en paralelo
    t0 = time.time()
    grouped_data = [
        g[['ingreso_total_log', 'satisfaccion_vida', 'afecto_puro']].values
        for _, g in sample_df.groupby('hogar_id')
    ]
    n_groups = len(grouped_data)

    def run_one_boot(seed):
        rng = np.random.RandomState(seed)
        idx = rng.choice(n_groups, size=n_groups, replace=True)
        mat = np.vstack([grouped_data[i] for i in idx])
        fit_eval = sm.nonparametric.lowess(mat[:, 1], mat[:, 0], xvals=x_grid, frac=0.35)
        fit_exp  = sm.nonparametric.lowess(mat[:, 2], mat[:, 0], xvals=x_grid, frac=0.35)
        return fit_eval, fit_exp

    results = Parallel(n_jobs=-1, batch_size=5)(delayed(run_one_boot)(42 + b) for b in range(bootstrap_b))
    boot_eval = np.array([r[0] for r in results])
    boot_exp  = np.array([r[1] for r in results])

    eval_ci_lower = np.percentile(boot_eval, 2.5, axis=0)
    eval_ci_upper = np.percentile(boot_eval, 97.5, axis=0)
    exp_ci_lower  = np.percentile(boot_exp, 2.5, axis=0)
    exp_ci_upper  = np.percentile(boot_exp, 97.5, axis=0)
    print(f'  - Cluster Bootstrap finalizado en {time.time() - t0:.1f} segundos.')

    scatter_sample = sample_df.sample(n=min(2500, len(sample_df)), random_state=42)
    etiqueta_n = f'{n_personas_muestra:,}'.replace(',', ' ')

    # --- FIGURA 5: EVALUATIVO ---
    print('Generando Figura 5: LOWESS Evaluativo...')
    fig5, ax5 = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    ax5.scatter(
        scatter_sample['ingreso_total_log'], scatter_sample['satisfaccion_vida'],
        alpha=0.08, color=COLOR_OBSERVA, s=14, edgecolors='none', label='Observaciones ECV (muestra)'
    )
    ax5.fill_between(
        x_grid, eval_ci_lower, eval_ci_upper, color=COLOR_BANDA_IC, alpha=0.32,
        label='IC 95 % (bootstrap por hogar)'
    )
    ax5.plot(x_grid, eval_ci_lower, color=COLOR_AZUL_OSCURO, linestyle='--', linewidth=0.8, alpha=0.55)
    ax5.plot(x_grid, eval_ci_upper, color=COLOR_AZUL_OSCURO, linestyle='--', linewidth=0.8, alpha=0.55)
    ax5.plot(
        x_grid, y_lowess_eval, color=COLOR_AZUL_OSCURO, linewidth=2.8,
        label=f'Ajuste LOWESS (n = {etiqueta_n})'
    )

    media_eval = (df_clean['satisfaccion_vida'] * df_clean['FEX_C']).sum() / df_clean['FEX_C'].sum()
    ax5.axhline(media_eval, color=COLOR_MEDIA, linestyle=':', linewidth=1.5, label=f'Media ponderada ({media_eval:.2f})')

    ax5.set_xlabel('Logaritmo del Ingreso Total del Hogar', fontweight='bold', labelpad=8)
    ax5.set_ylabel('Satisfacción con la Vida (0–10)', fontweight='bold', labelpad=8)
    ax5.set_ylim(0, 10.3)
    ax5.set_yticks(range(0, 11, 2))
    ax5.set_xlim(x_min - 0.2, x_max + 0.2)
    ax5.grid(True, linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax5.set_facecolor('#ffffff')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    ax5.legend(frameon=True, facecolor='white', edgecolor='#d0d0d0', loc='lower right')
    plt.tight_layout()

    guardar_figura(fig5, out_dir, 'Figura5_LOWESS_Evaluativo')

    # --- FIGURA 6: EXPERIENCIAL (3 ÍTEMS) ---
    print('Generando Figura 6: LOWESS Experiencial (3 ítems)...')
    fig6, ax6 = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    ax6.scatter(
        scatter_sample['ingreso_total_log'], scatter_sample['afecto_puro'],
        alpha=0.08, color=COLOR_OBSERVA, s=14, edgecolors='none', label='Observaciones ECV (muestra)'
    )
    ax6.fill_between(
        x_grid, exp_ci_lower, exp_ci_upper, color=COLOR_BANDA_IC, alpha=0.32,
        label='IC 95 % (bootstrap por hogar)'
    )
    ax6.plot(x_grid, exp_ci_lower, color=COLOR_AZUL_OSCURO, linestyle='--', linewidth=0.8, alpha=0.55)
    ax6.plot(x_grid, exp_ci_upper, color=COLOR_AZUL_OSCURO, linestyle='--', linewidth=0.8, alpha=0.55)
    ax6.plot(
        x_grid, y_lowess_exp, color=COLOR_AZUL_OSCURO, linewidth=2.8,
        label=f'Ajuste LOWESS (n = {etiqueta_n})'
    )

    media_exp = (df_clean['afecto_puro'] * df_clean['FEX_C']).sum() / df_clean['FEX_C'].sum()
    ax6.axhline(media_exp, color=COLOR_MEDIA, linestyle=':', linewidth=1.5, label=f'Media ponderada ({media_exp:.2f})')

    ax6.set_xlabel('Logaritmo del Ingreso Total del Hogar', fontweight='bold', labelpad=8)
    ax6.set_ylabel('Bienestar Experiencial (0–10)', fontweight='bold', labelpad=8)
    ax6.set_ylim(0, 10.3)
    ax6.set_yticks(range(0, 11, 2))
    ax6.set_xlim(x_min - 0.2, x_max + 0.2)
    ax6.grid(True, linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax6.set_facecolor('#ffffff')
    ax6.spines['top'].set_visible(False)
    ax6.spines['right'].set_visible(False)
    ax6.legend(frameon=True, facecolor='white', edgecolor='#d0d0d0', loc='lower right')
    plt.tight_layout()

    guardar_figura(fig6, out_dir, 'Figura6_LOWESS_Experiencial')


def generar_figura_7(ruta_datos, out_dir):
    """
    Figura 7: Comparación del Coeficiente de Determinación (R2 ± 1 DE) entre las
    15 especificaciones del Cuadro 5, leídas directamente desde el archivo Excel
    generado por 02_evaluacion_group_kfold.py para garantizar coherencia total.
    """
    print('Generando Figura 7: Comparación del Desempeño Predictivo (R2 ± 1 DE)...')
    excel_res = os.path.join(ruta_datos, 'resultados_group_kfold_y_holdout.xlsx')
    if not os.path.exists(excel_res):
        raise FileNotFoundError(
            f'No se encontró {excel_res}. Ejecute primero 02_evaluacion_group_kfold.py '
            'para generar la Figura 7 desde la misma corrida del Cuadro 5.'
        )

    df_eval = pd.read_excel(excel_res, sheet_name='Evaluativo')
    df_exp  = pd.read_excel(excel_res, sheet_name='Experiencial Puro')

    # Validar alineación de modelos entre ambos paneles
    assert list(df_eval['Modelo']) == list(df_exp['Modelo']), (
        'Los modelos de las hojas Evaluativo y Experiencial Puro no coinciden.'
    )

    modelos = df_eval['Modelo'].tolist()
    r2_eval = df_eval['R2_CV_Mean'].astype(float).tolist()
    de_eval = df_eval['R2_CV_SD'].astype(float).tolist()
    r2_exp  = df_exp['R2_CV_Mean'].astype(float).tolist()
    de_exp  = df_exp['R2_CV_SD'].astype(float).tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 7.8), sharey=True, dpi=300)
    y_pos = np.arange(len(modelos))
    x_lim_sup = max(max(v + e for v, e in zip(r2_eval, de_eval)), max(v + e for v, e in zip(r2_exp, de_exp))) + 0.085

    def _color_familia(nombre):
        if nombre.startswith('Estructurado clásico'):
            return '#1f3b5c'
        if nombre.startswith('Solo texto'):
            return '#9aa5b1'
        if nombre.startswith('Híbrido'):
            return '#d97c38'
        return '#3572a5'  # Saturados

    colores = [_color_familia(m) for m in modelos]
    err_kw = {'elinewidth': 1.0, 'capthick': 1.0, 'ecolor': '#333333'}

    # Panel A: Bienestar Evaluativo
    ax1.barh(y_pos, r2_eval, xerr=de_eval, align='center', color=colores,
             capsize=3, height=0.72, alpha=0.92, error_kw=err_kw)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(modelos, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel(r'$R^2$ (validación cruzada, media $\pm$ 1 DE)', fontsize=10, labelpad=8)
    ax1.set_title('Bienestar evaluativo (satisfacción con la vida)', fontsize=11, fontweight='bold', pad=10)
    ax1.set_xlim(0, x_lim_sup)
    ax1.grid(axis='x', linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax1.set_axisbelow(True)
    ax1.set_facecolor('#ffffff')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    for i, (v, err) in enumerate(zip(r2_eval, de_eval)):
        ax1.text(v + err + 0.011, i, f'{v:.3f}', va='center', fontsize=9, color='#222222')

    # Panel B: Bienestar Experiencial
    ax2.barh(y_pos, r2_exp, xerr=de_exp, align='center', color=colores,
             capsize=3, height=0.72, alpha=0.92, error_kw=err_kw)
    ax2.set_xlabel(r'$R^2$ (validación cruzada, media $\pm$ 1 DE)', fontsize=10, labelpad=8)
    ax2.set_title('Bienestar experiencial (afecto)', fontsize=11, fontweight='bold', pad=10)
    ax2.set_xlim(0, x_lim_sup)
    ax2.grid(axis='x', linestyle='--', alpha=0.35, color=COLOR_GRID)
    ax2.set_axisbelow(True)
    ax2.set_facecolor('#ffffff')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    for i, (v, err) in enumerate(zip(r2_exp, de_exp)):
        ax2.text(v + err + 0.011, i, f'{v:.3f}', va='center', fontsize=9, color='#222222')

    plt.tight_layout()

    guardar_figura(fig, out_dir, 'figura7_comparacion_r2')

# -----------------------------------------------------------------------------
# 5. FUNCIÓN PRINCIPAL
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Generador Maestro de Figuras Oficiales (1 a 7)')
    parser.add_argument(
        '--figuras', nargs='+', type=int, default=[1, 2, 3, 4, 5, 6, 7],
        help='Lista de figuras a generar (ejemplo: --figuras 1 2 5 6 7)'
    )
    parser.add_argument(
        '--bootstrap_b', type=int, default=200,
        help='Número de réplicas de Cluster Bootstrap para LOWESS (default: 200)'
    )
    args = parser.parse_args()

    print('=' * 75)
    print('  GENERACIÓN MAESTRA DE FIGURAS OFICIALES (1 A 7)')
    print('  Autor: Wilson Daniel Gaona Guacaneme | Maestría en Estadística Aplicada')
    print('=' * 75)

    t_inicio = time.time()
    ruta_datos, out_dir = obtener_rutas()
    print(f'Ruta de datos:   {ruta_datos}')
    print(f'Carpeta salida:  {out_dir}')

    necesita_datos = any(f in args.figuras for f in [1, 2, 3, 4, 5, 6])
    df, df_clean = cargar_datos(ruta_datos) if necesita_datos else (None, None)

    if 1 in args.figuras:
        generar_figura_1(df, out_dir)
    if 2 in args.figuras:
        generar_figura_2(df, out_dir)
    if 3 in args.figuras:
        generar_figura_3(df, out_dir)
    if 4 in args.figuras:
        generar_figura_4(df, out_dir)
    if 5 in args.figuras or 6 in args.figuras:
        generar_figuras_5_y_6(df_clean, out_dir, bootstrap_b=args.bootstrap_b)
    if 7 in args.figuras:
        generar_figura_7(ruta_datos, out_dir)

    t_total = time.time() - t_inicio
    print('\n' + '=' * 75)
    print(f'  ¡PROCESO COMPLETADO EXITOSAMENTE EN {t_total:.1f} SEGUNDOS!')
    print('  Figuras exportadas en formato PDF vectorial y PNG (300 DPI).')
    print('=' * 75)

if __name__ == '__main__':
    main()
