#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02. Evaluación Predictiva Comparativa (10-Folds GroupKFold + Test Holdout 10%)
==============================================================================
Evalúa las 15 especificaciones oficiales del Cuadro 5 de la tesis sobre ambas
dimensiones del bienestar subjetivo (evaluativo y experiencial afectivo de 3 ítems):
  - Partición 90 % desarrollo / 10 % prueba reservada (agrupada por hogar).
  - Validación cruzada de 10 pliegues agrupada por hogar (GroupKFold) sobre el 90 %
    para estimar el desempeño fuera de muestra (LightGBM con hiperparámetros
    estándar de 100 árboles; RidgeCV con selección interna de alpha por LOO-CV).
  - Reajuste final sobre el 90 % de desarrollo y evaluación en el 10 % reservado.
  - Pruebas pareadas pliegue a pliegue con desviación estándar muestral (ddof=1),
    cuantil exacto de Student (gl = 9), p-valores reales y corrección de
    Nadeau y Bengio (2003) para pliegues correlacionados.
  - Desglose por subgrupos sociodemográficos (sexo y edad) con R2 y RMSE (Cuadro 4).
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, t as student_t
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
from patsy import dmatrix

warnings.filterwarnings('ignore')

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
_cand_1 = os.path.abspath(os.path.join(RUTA_BASE, '..'))
_cand_2 = os.path.abspath(os.path.join(RUTA_BASE, '..', '..'))
RUTA_DATOS = _cand_1 if os.path.exists(os.path.join(_cand_1, 'base_final_embedings.csv')) else _cand_2
KEY_COLS = ['DIRECTORIO', 'SECUENCIA_P', 'ORDEN']

print('=== PASO 1: CARGANDO MICRODATOS Y LLAVES COMPUESTAS DE HOGAR Y PERSONA ===')
base_trabajo = pd.read_excel(os.path.join(RUTA_DATOS, 'validacion_final.xlsx'))
if 'satisfaccion_trabajo' in base_trabajo.columns and 'satisfaccion_ocupacion' not in base_trabajo.columns:
    base_trabajo['satisfaccion_ocupacion'] = base_trabajo['satisfaccion_trabajo']

base_raw = pd.read_csv(os.path.join(RUTA_DATOS, 'base_final_embedings.csv'))
if 'satisfaccion_trabajo' in base_raw.columns and 'satisfaccion_ocupacion' not in base_raw.columns:
    base_raw['satisfaccion_ocupacion'] = base_raw['satisfaccion_trabajo']

assert len(base_trabajo) == len(base_raw), (
    f'Desalineación de filas entre validacion_final ({len(base_trabajo)}) y base_raw ({len(base_raw)})'
)

# Recuperación del valor 0 en satisfaccion_vida (escala oficial 0-10 de la ECV 2024)
n_na_sv = int(base_trabajo['satisfaccion_vida'].isna().sum())
if n_na_sv > 0:
    base_trabajo['satisfaccion_vida'] = base_trabajo['satisfaccion_vida'].fillna(0.0)
    print(f'  - Recuperados {n_na_sv:,} registros con valor 0 en satisfaccion_vida (escala 0-10).')

# Llave de conglomerado de hogar (DIRECTORIO + SECUENCIA_P) y llave de persona (DIRECTORIO + SECUENCIA_P + ORDEN)
hogar_id = base_raw['DIRECTORIO'].astype(str) + '_' + base_raw['SECUENCIA_P'].astype(str)
df_llaves = base_raw[KEY_COLS].copy()

print('\n=== PASO 2: CARGANDO REPRESENTACIONES VECTORIALES (EMBEDDINGS) ===')
def cargar_embeddings(ruta_csv, prefijo, df_llaves_ref):
    """
    Carga embeddings y los alinea con la base de referencia.
    Si el archivo contiene la llave compuesta (DIRECTORIO, SECUENCIA_P, ORDEN),
    realiza un merge explícito por llave; de lo contrario, valida el conteo exacto
    de filas con advertencia explícita.
    """
    emb_df = pd.read_csv(ruta_csv).drop(columns=['Unnamed: 0'], errors='ignore')

    # Formato especial si viene en columna 'embedding' como string
    if 'embedding' in emb_df.columns:
        keys_present = [c for c in KEY_COLS if c in emb_df.columns]
        parsed = emb_df['embedding'].apply(
            lambda x: np.fromstring(x.replace('\n', ' ').strip('[]'), sep=' ') if isinstance(x, str) else x
        )
        mat = pd.DataFrame(parsed.tolist())
        mat.columns = [f'{prefijo}_{c}' for c in mat.columns]
        if len(keys_present) == len(KEY_COLS):
            for k in KEY_COLS:
                mat[k] = emb_df[k].values
            emb_df = mat
        else:
            emb_df = mat

    if all(c in emb_df.columns for c in KEY_COLS):
        emb_cols = [c for c in emb_df.columns if c not in KEY_COLS]
        rename_map = {c: (c if str(c).startswith(f'{prefijo}_') else f'{prefijo}_{c}') for c in emb_cols}
        emb_df = emb_df.rename(columns=rename_map)
        merged = df_llaves_ref.merge(emb_df, on=KEY_COLS, how='left', validate='one_to_one')
        final_cols = list(rename_map.values())
        assert not merged[final_cols].isna().any().any(), f'Hay llaves sin embedding en {ruta_csv}'
        print(f'  - [{prefijo}] Alineación exacta por llave compuesta (DIRECTORIO, SECUENCIA_P, ORDEN): {merged[final_cols].shape}')
        out = merged[final_cols].astype(np.float32)
        out.index = df_llaves_ref.index
        return out
    else:
        assert len(emb_df) == len(df_llaves_ref), (
            f'Filas no coinciden en {ruta_csv}: {len(emb_df)} vs {len(df_llaves_ref)}'
        )
        emb_df = emb_df.astype(np.float32)
        emb_df.columns = [c if str(c).startswith(f'{prefijo}_') else f'{prefijo}_{c}' for c in emb_df.columns]
        emb_df.index = df_llaves_ref.index
        print(f'  - [{prefijo}] Advertencia: archivo sin columnas llave; alineado por orden verificado ({emb_df.shape}, float32).')
        print('    (Al regenerar embeddings con los scripts actualizados de fase 2 se incluirá llave compuesta).')
        return emb_df

openai_path = os.path.join(RUTA_DATOS, 'embeding generados con text-embedding-3-small.csv')
qwen_path = os.path.join(RUTA_DATOS, 'embeding generados con qwen.csv')

openai_df = cargar_embeddings(openai_path, 'openai', df_llaves)
qwen_mat = cargar_embeddings(qwen_path, 'qwen', df_llaves)

print('\n=== PASO 3: CONSTRUYENDO MATRIZ CLÁSICA / TRADICIONAL ===')
variables_tradicionales = [
    'sexo_nacimiento', 'FEX_C', 'nivel_educativo_alcanzado',
    'ingreso_total_log', 'estado_conyugal', 'satisfaccion_ocupacion',
    'satisfaccion_salud', 'P1_DEPARTAMENTO', 'grupo_edad'
]

var_eval = 'satisfaccion_vida'
var_exp_puro = 'afecto_puro'

base_modelo_ml = base_trabajo[variables_tradicionales + [var_eval]].copy()
base_modelo_ml['sexo_nacimiento'] = base_modelo_ml['sexo_nacimiento'].astype(str)
base_modelo_ml['nivel_educativo_alcanzado'] = base_modelo_ml['nivel_educativo_alcanzado'].fillna('Sin información').astype(str)

# Construcción del índice de afecto puro (3 ítems de balance afectivo)
base_modelo_ml[var_exp_puro] = (
    base_raw['felicidad_ayer'] + base_raw['preocupacion_ayer_inv'] + base_raw['tristeza_ayer_inv']
) / 3.0

categoricas = [
    'sexo_nacimiento', 'nivel_educativo_alcanzado', 'estado_conyugal',
    'satisfaccion_ocupacion', 'satisfaccion_salud', 'grupo_edad', 'P1_DEPARTAMENTO'
]
splines = dmatrix(
    'bs(ingreso_total_log, df=4, degree=3, include_intercept=False) - 1',
    {'ingreso_total_log': base_modelo_ml['ingreso_total_log']},
    return_type='dataframe'
)
X_dummies = pd.get_dummies(base_modelo_ml[categoricas], drop_first=True)
X_trad = pd.concat([X_dummies, splines], axis=1)
X_trad.columns = [re.sub(r'[^\w]', '_', str(c)) for c in X_trad.columns]

X_hib_openai = pd.concat([X_trad, openai_df], axis=1)
X_hib_qwen = pd.concat([X_trad, qwen_mat], axis=1)

print('\n=== PASO 3.1: CONSTRUYENDO MATRIZ SATURADA COMPLETA Y SATURADA COMPARABLE ===')
cols_to_drop = [
    'Unnamed: 0', 'DIRECTORIO', 'SECUENCIA_P', 'SECUENCIA_ENCUESTA', 'ORDEN',
    'orden_informante_x', 'orden_informante_y', 'FEX_C', 'FEX', 'PROB_IAG',
    'tipo_documento', 'quien_contesta_capitulo',
    'satisfaccion_vida', 'bienestar_experiencial', 'bienestar_experiencial_entero',
    'felicidad_ayer', 'tristeza_ayer', 'preocupacion_ayer',
    'vida_vale_la_pena', 'escalera_situacion_actual', 'auto_percepcion',
    'afecto_positivo', 'afecto_negativo',
    'preocupacion_ayer_inv', 'tristeza_ayer_inv', 'afecto_negativo_inv',
]

# Exclusiones específicas para el "Saturado Comparable" (mismo universo informativo que el híbrido):
# Excluye las tres satisfacciones adicionales que no están en el bloque clásico (ingresos, tiempo libre
# y seguridad) y las variables derivadas excluidas de la serialización; conserva salud y ocupación.
EXCLUIR_COMPARABLE = [
    'satisfaccion_ingresos', 'satisfaccion_tiempo_libre', 'satisfaccion_seguridad',
    'ingreso', 'ingreso_mensual_hogar', 'ingreso_mensual_unidad_gasto',
    'ingreso_mensual_empleo', 'ingreso_mensual_otra_unidad',
    'ingreso_total', 'ingreso_per_capita',
    'edad', 'fecha_nacimiento', 'grado_aprobado', 'REGION'
]

# Evitar duplicar satisfaccion_trabajo y satisfaccion_ocupacion en las matrices saturadas
cols_dup_ocup = ['satisfaccion_trabajo'] if 'satisfaccion_ocupacion' in base_raw.columns else []

cols_keep_full = [c for c in base_raw.columns if c not in cols_to_drop and c not in cols_dup_ocup]
cols_keep_comp = [c for c in cols_keep_full if c not in EXCLUIR_COMPARABLE]

def dummificar_matriz(columnas):
    X_sub = base_raw[columnas].copy()
    cat_c, num_c = [], []
    for c in X_sub.columns:
        if X_sub[c].dtype == 'object' or X_sub[c].nunique() < 15:
            cat_c.append(c)
        else:
            num_c.append(c)
    for c in num_c:
        X_sub[c] = pd.to_numeric(X_sub[c], errors='coerce').fillna(0)
    for c in cat_c:
        X_sub[c] = X_sub[c].fillna('No aplica').astype(str)

    X_d = pd.get_dummies(X_sub[cat_c], drop_first=True)
    X_out = pd.concat([X_sub[num_c], X_d], axis=1)
    # Limpiar nombres y garantizar unicidad estricta para LightGBM
    raw_names = [re.sub(r'[^\w]', '_', str(c)) for c in X_out.columns]
    seen, unique_names = {}, []
    for nm in raw_names:
        if nm in seen:
            seen[nm] += 1
            unique_names.append(f'{nm}__{seen[nm]}')
        else:
            seen[nm] = 0
            unique_names.append(nm)
    X_out.columns = unique_names
    return X_out.astype(np.float32)

print('Dummificando Matriz Saturada Completa...')
X_trad_ampliada = dummificar_matriz(cols_keep_full)

print('Dummificando Matriz Saturada Comparable (Mismo universo del híbrido)...')
X_sat_comparable = dummificar_matriz(cols_keep_comp)

print('Construyendo Matriz Saturada + Embeddings OpenAI...')
X_sat_plus_openai = pd.concat([X_trad_ampliada, openai_df], axis=1)

print('Dimensiones reales (p columnas):')
print(f'  - Clásico:             p = {X_trad.shape[1]}')
print(f'  - Híbrido OpenAI:      p = {X_hib_openai.shape[1]}')
print(f'  - Híbrido Qwen:        p = {X_hib_qwen.shape[1]}')
print(f'  - Saturado Comparable: p = {X_sat_comparable.shape[1]}')
print(f'  - Saturado Completo:   p = {X_trad_ampliada.shape[1]}')
print(f'  - Saturado + OpenAI:   p = {X_sat_plus_openai.shape[1]}')

pesos = base_modelo_ml['FEX_C']

# Partición 90 % Desarrollo / 10 % Test Holdout agrupada por hogar
gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
dev_idx, test_idx = next(gss.split(base_modelo_ml, groups=hogar_id))

def evaluar_modelo(X_mat, var_target, tipo_modelo='lgb'):
    y = base_modelo_ml[var_target]

    X_dev, y_dev, w_dev, hogar_dev = X_mat.iloc[dev_idx], y.iloc[dev_idx], pesos.iloc[dev_idx], hogar_id.iloc[dev_idx]
    X_te, y_te, w_te = X_mat.iloc[test_idx], y.iloc[test_idx], pesos.iloc[test_idx]

    gkf = GroupKFold(n_splits=10)
    r2_folds, rmse_folds, mae_folds, tau_folds = [], [], [], []

    for train_idx, val_idx in gkf.split(X_dev, y_dev, groups=hogar_dev):
        X_tr, X_val = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
        y_tr, y_val = y_dev.iloc[train_idx], y_dev.iloc[val_idx]
        w_tr, w_val = w_dev.iloc[train_idx], w_dev.iloc[val_idx]

        if tipo_modelo == 'lgb':
            model = lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1, n_jobs=4)
            model.fit(X_tr, y_tr, sample_weight=w_tr)
            y_pred_val = model.predict(X_val)
        else:
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            X_val_sc = scaler.transform(X_val)
            model = RidgeCV(alphas=np.logspace(-3, 3, 50))
            model.fit(X_tr_sc, y_tr, sample_weight=w_tr)
            y_pred_val = model.predict(X_val_sc)

        r2_folds.append(r2_score(y_val, y_pred_val, sample_weight=w_val))
        rmse_folds.append(np.sqrt(mean_squared_error(y_val, y_pred_val, sample_weight=w_val)))
        mae_folds.append(mean_absolute_error(y_val, y_pred_val, sample_weight=w_val))
        t_val, _ = kendalltau(y_val, y_pred_val)
        tau_folds.append(t_val)

    # Reajuste en el 90 % de desarrollo y evaluación en el 10 % reservado (Test Holdout)
    if tipo_modelo == 'lgb':
        model_final = lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1, n_jobs=4)
        model_final.fit(X_dev, y_dev, sample_weight=w_dev)
        y_pred_te = model_final.predict(X_te)
    else:
        scaler_final = StandardScaler()
        X_dev_sc = scaler_final.fit_transform(X_dev)
        X_te_sc = scaler_final.transform(X_te)
        model_final = RidgeCV(alphas=np.logspace(-3, 3, 50))
        model_final.fit(X_dev_sc, y_dev, sample_weight=w_dev)
        y_pred_te = model_final.predict(X_te_sc)

    r2_te = r2_score(y_te, y_pred_te, sample_weight=w_te)
    rmse_te = np.sqrt(mean_squared_error(y_te, y_pred_te, sample_weight=w_te))
    mae_te = mean_absolute_error(y_te, y_pred_te, sample_weight=w_te)
    tau_te, _ = kendalltau(y_te, y_pred_te)

    r2_mean = float(np.mean(r2_folds))
    r2_sd = float(np.std(r2_folds, ddof=1))

    res_resumen = {
        'R2_CV_Mean': r2_mean,
        'R2_CV_SD': r2_sd,
        'R2 (10-Folds Val)': f'{r2_mean:.3f} ± {r2_sd:.3f}',
        'R2 (Test 10% Holdout)': round(float(r2_te), 4),
        'Kendall Tau (Test)': round(float(tau_te), 4),
        'RMSE (Test)': round(float(rmse_te), 4),
        'MAE (Test)': round(float(mae_te), 4),
        'p_dimension': int(X_mat.shape[1]),
    }

    return res_resumen, r2_folds, y_pred_te

# Las 15 especificaciones oficiales reportadas en el Cuadro 5 y la Figura 7
modelos = [
    ('Estructurado clásico (LightGBM)', X_trad, 'lgb'),
    ('Estructurado clásico (Ridge)', X_trad, 'ridge'),
    ('Solo texto (Qwen) (LightGBM)', qwen_mat, 'lgb'),
    ('Solo texto (Qwen) (Ridge)', qwen_mat, 'ridge'),
    ('Solo texto (OpenAI) (LightGBM)', openai_df, 'lgb'),
    ('Solo texto (OpenAI) (Ridge)', openai_df, 'ridge'),
    ('Híbrido (Qwen) (LightGBM)', X_hib_qwen, 'lgb'),
    ('Híbrido (Qwen) (Ridge)', X_hib_qwen, 'ridge'),
    ('Híbrido (OpenAI) (LightGBM)', X_hib_openai, 'lgb'),
    ('Híbrido (OpenAI) (Ridge)', X_hib_openai, 'ridge'),
    ('Saturado comparable (LightGBM)', X_sat_comparable, 'lgb'),
    ('Saturado comparable (Ridge)', X_sat_comparable, 'ridge'),
    ('Saturado completo (LightGBM)', X_trad_ampliada, 'lgb'),
    ('Saturado completo (Ridge)', X_trad_ampliada, 'ridge'),
    ('Saturado completo + OpenAI (LightGBM)', X_sat_plus_openai, 'lgb'),
]

out_excel = os.path.join(RUTA_DATOS, 'resultados_group_kfold_y_holdout.xlsx')
res_eval, res_exp = [], []
folds_eval_dict, folds_exp_dict = {}, {}
preds_test_eval, preds_test_exp = {}, {}

df_test = base_trabajo.iloc[test_idx].copy()
df_test['FEX_C_test'] = pesos.iloc[test_idx]

print('\n=== INICIANDO EVALUACIÓN CON 10-FOLDS GROUP KFOLD + TEST HOLDOUT 10% ===')
for nombre, X_m, m_type in modelos:
    print(f'--> Evaluando: {nombre} | Evaluativo...')
    res_m, r2_f, y_pr = evaluar_modelo(X_m, var_eval, tipo_modelo=m_type)
    res_m['Modelo'] = nombre
    res_eval.append(res_m)
    folds_eval_dict[nombre] = r2_f
    preds_test_eval[nombre] = y_pr

    print(f'--> Evaluando: {nombre} | Experiencial (Afectivo 3 ítems)...')
    res_m_exp, r2_f_exp, y_pr_exp = evaluar_modelo(X_m, var_exp_puro, tipo_modelo=m_type)
    res_m_exp['Modelo'] = nombre
    res_exp.append(res_m_exp)
    folds_exp_dict[nombre] = r2_f_exp
    preds_test_exp[nombre] = y_pr_exp

# -----------------------------------------------------------------------------
# PRUEBAS PAREADAS PLIEGUE A PLIEGUE (t pareada estándar + Nadeau & Bengio 2003)
# -----------------------------------------------------------------------------
def calcular_diferencias_pareadas(folds_dict, target_label):
    pares = [
        ('Híbrido OpenAI (LGBM) vs Clásico (LGBM)', 'Híbrido (OpenAI) (LightGBM)', 'Estructurado clásico (LightGBM)'),
        ('Híbrido OpenAI (Ridge) vs Clásico (Ridge)', 'Híbrido (OpenAI) (Ridge)', 'Estructurado clásico (Ridge)'),
        ('Híbrido Qwen (LGBM) vs Clásico (LGBM)', 'Híbrido (Qwen) (LightGBM)', 'Estructurado clásico (LightGBM)'),
        ('Híbrido Qwen (Ridge) vs Clásico (Ridge)', 'Híbrido (Qwen) (Ridge)', 'Estructurado clásico (Ridge)'),
        ('Saturado Comp (LGBM) vs Híbrido OpenAI (LGBM)', 'Saturado comparable (LightGBM)', 'Híbrido (OpenAI) (LightGBM)'),
        ('Saturado Comp (Ridge) vs Híbrido OpenAI (Ridge)', 'Saturado comparable (Ridge)', 'Híbrido (OpenAI) (Ridge)'),
        ('Saturado+OpenAI (LGBM) vs Saturado Completo (LGBM)', 'Saturado completo + OpenAI (LightGBM)', 'Saturado completo (LightGBM)'),
    ]
    diff_records = []
    pliegues_dict = {}

    for comp_name, m_a, m_b in pares:
        if m_a in folds_dict and m_b in folds_dict:
            arr_a = np.array(folds_dict[m_a], dtype=float)
            arr_b = np.array(folds_dict[m_b], dtype=float)
            diff = arr_a - arr_b
            k = len(diff)
            gl = k - 1
            t_crit = float(student_t.ppf(0.975, df=gl))  # ~2.2622 para gl = 9

            media = float(np.mean(diff))
            sd = float(np.std(diff, ddof=1))  # Desviación estándar muestral (n - 1)

            # 1. Prueba t pareada estándar
            se_std = sd / np.sqrt(k)
            t_std = np.nan if se_std == 0 else media / se_std
            p_std = np.nan if np.isnan(t_std) else float(2.0 * student_t.sf(abs(t_std), df=gl))

            # 2. Corrección de Nadeau y Bengio (2003) para validación cruzada k-fold
            #    Var_NB = (1/k + n_val / n_train) * s_diff^2 = (1/10 + 1/9) * s_diff^2
            factor_nb = np.sqrt((1.0 / k) + (1.0 / (k - 1)))
            se_nb = sd * factor_nb
            t_nb = np.nan if se_nb == 0 else media / se_nb
            p_nb = np.nan if np.isnan(t_nb) else float(2.0 * student_t.sf(abs(t_nb), df=gl))

            diff_records.append({
                'Comparación': comp_name,
                'Variable': target_label,
                'k_pliegues': k,
                'Pliegues_Positivos': int(np.sum(diff > 0)),
                'Delta_Media_R2': media,
                'Delta_DE_Muestral': sd,
                'SE_Estandar': se_std,
                't_Estandar': t_std,
                'p_valor_Estandar': p_std,
                'IC95_Inf_Estandar': media - t_crit * se_std,
                'IC95_Sup_Estandar': media + t_crit * se_std,
                'SE_Nadeau_Bengio': se_nb,
                't_Nadeau_Bengio': t_nb,
                'p_valor_Nadeau_Bengio': p_nb,
                'IC95_Inf_NB': media - t_crit * se_nb,
                'IC95_Sup_NB': media + t_crit * se_nb,
            })
            pliegues_dict[comp_name] = diff

    return pd.DataFrame(diff_records), pd.DataFrame(pliegues_dict)

df_diff_eval, df_pliegues_diff_eval = calcular_diferencias_pareadas(folds_eval_dict, 'Evaluativo')
df_diff_exp, df_pliegues_diff_exp = calcular_diferencias_pareadas(folds_exp_dict, 'Experiencial (3 ítems)')
df_diff_total = pd.concat([df_diff_eval, df_diff_exp], ignore_index=True)

# -----------------------------------------------------------------------------
# DESEMPEÑO POR SUBGRUPOS SOCIODEMOGRÁFICOS (SEXO Y EDAD) EN TEST SET (CUADRO 4)
# Incluye R2 ponderado y RMSE ponderado
# -----------------------------------------------------------------------------
subgrupos_records = []
y_exp_test = (
    base_raw.iloc[test_idx]['felicidad_ayer']
    + base_raw.iloc[test_idx]['preocupacion_ayer_inv']
    + base_raw.iloc[test_idx]['tristeza_ayer_inv']
) / 3.0

for var_name, y_true, preds_dict in [
    ('Evaluativo', df_test['satisfaccion_vida'].values, preds_test_eval),
    ('Experiencial', y_exp_test.values, preds_test_exp),
]:
    modelos_oe5 = [
        ('Clásico (LGBM)', 'Estructurado clásico (LightGBM)'),
        ('Híbrido OpenAI (LGBM)', 'Híbrido (OpenAI) (LightGBM)'),
        ('Saturado Comp (LGBM)', 'Saturado comparable (LightGBM)'),
        ('Saturado Completo (LGBM)', 'Saturado completo (LightGBM)'),
    ]
    for mod_label, mod_key in modelos_oe5:
        if mod_key in preds_dict:
            y_p = preds_dict[mod_key]
            for col_sub, label_sub in [('sexo_nacimiento', 'Sexo'), ('grupo_edad', 'Grupo_Edad')]:
                for cat in sorted(df_test[col_sub].dropna().astype(str).unique()):
                    mask = (df_test[col_sub].astype(str).values == cat)
                    w_sub = df_test['FEX_C_test'].values[mask]
                    r2_s = r2_score(y_true[mask], y_p[mask], sample_weight=w_sub)
                    rmse_s = np.sqrt(mean_squared_error(y_true[mask], y_p[mask], sample_weight=w_sub))
                    subgrupos_records.append({
                        'Variable': var_name,
                        'Modelo': mod_label,
                        'Subgrupo': label_sub,
                        'Categoria': cat,
                        'N_Test': int(mask.sum()),
                        'R2_Test': round(float(r2_s), 4),
                        'RMSE_Test': round(float(rmse_s), 4),
                    })

df_oe5 = pd.DataFrame(subgrupos_records)

# Ordenar columnas de resumen
cols_orden = [
    'Modelo', 'p_dimension', 'R2 (10-Folds Val)', 'R2_CV_Mean', 'R2_CV_SD',
    'R2 (Test 10% Holdout)', 'Kendall Tau (Test)', 'RMSE (Test)', 'MAE (Test)'
]
df_eval_out = pd.DataFrame(res_eval)[cols_orden]
df_exp_out = pd.DataFrame(res_exp)[cols_orden]

# Guardar todos los resultados consolidados en Excel
with pd.ExcelWriter(out_excel) as writer:
    df_eval_out.to_excel(writer, sheet_name='Evaluativo', index=False)
    df_exp_out.to_excel(writer, sheet_name='Experiencial Puro', index=False)
    df_diff_total.to_excel(writer, sheet_name='Diferencias_Pareadas', index=False)
    df_pliegues_diff_eval.to_excel(writer, sheet_name='Diff_Pliegues_Evaluativo', index=False)
    df_pliegues_diff_exp.to_excel(writer, sheet_name='Diff_Pliegues_Experiencial', index=False)
    pd.DataFrame(folds_eval_dict).to_excel(writer, sheet_name='Folds_Raw_Evaluativo', index=False)
    pd.DataFrame(folds_exp_dict).to_excel(writer, sheet_name='Folds_Raw_Experiencial', index=False)
    df_oe5.to_excel(writer, sheet_name='Desempeño_Subgrupos_OE5', index=False)

print('\n¡Evaluación integral finalizada con éxito!')
print(f'Resultados consolidados guardados en: {out_excel}')
