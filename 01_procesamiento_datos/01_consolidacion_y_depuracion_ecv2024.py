#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01. Consolidación, Depuración y Auditoría — ECV 2024 (DANE, Catálogo 861)
=========================================================================
Une los siete módulos oficiales de la Encuesta Nacional de Calidad de Vida
(ECV) 2024 del DANE, aplica el tratamiento de saltos lógicos según el
diccionario oficial, renombra las variables, filtra la población objetivo de
15 años o más con respuesta válida en bienestar subjetivo (N = 178 511 en
85 384 hogares, conservando la escala completa 0-10 en satisfacción con la
vida), construye el índice afectivo puro de 3 ítems y genera automáticamente:

  1. base_final_embedings.csv               (matriz completa depurada)
  2. validacion_final.xlsx                  (variables clásicas etiquetadas)
  3. estadisticos_descriptivos_ecv2024.xlsx (tabla de descriptivos ponderados)

Uso:
  - Modo automático: si base_final_embedings.csv no existe, consolida desde
    los 7 CSV crudos del DANE (ubicados en ./datos/ o en la carpeta de datos).
    Si ya existe, audita y genera validacion_final.xlsx si faltara.
  - Forzar reconstrucción desde cero:
      python 01_procesamiento_datos/01_consolidacion_y_depuracion_ecv2024.py --reconstruir
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
_cand_1 = os.path.abspath(os.path.join(RUTA_BASE, '..'))
_cand_2 = os.path.abspath(os.path.join(RUTA_BASE, '..', '..'))
if os.path.exists(os.path.join(_cand_1, 'base_final_embedings.csv')) or os.path.exists(os.path.join(_cand_1, 'datos')):
    RUTA_DATOS = _cand_1
else:
    RUTA_DATOS = _cand_2

SEXO_MAP = {1: 'Hombre', 2: 'Mujer', '1': 'Hombre', '2': 'Mujer'}

DANE_MAP = {
    5: 'Antioquia', 8: 'Atlántico', 11: 'Bogotá D.C.', 13: 'Bolívar',
    15: 'Boyacá', 17: 'Caldas', 18: 'Caquetá', 19: 'Cauca', 20: 'Cesar',
    23: 'Córdoba', 25: 'Cundinamarca', 27: 'Chocó', 41: 'Huila',
    44: 'La Guajira', 47: 'Magdalena', 50: 'Meta', 52: 'Nariño',
    54: 'Norte de Santander', 63: 'Quindío', 66: 'Risaralda', 68: 'Santander',
    70: 'Sucre', 73: 'Tolima', 76: 'Valle del Cauca', 81: 'Arauca',
    85: 'Casanare', 86: 'Cauca', 88: 'Cundinamarca', 91: 'Bogotá D.C.',
    94: 'Bolívar', 95: 'Boyacá', 97: 'Caldas', 99: 'Caquetá',
}

EDUCACION_INV_MAP = {
    'Ninguno': '1', 'Preescolar': '2', 'Básica primaria (1º - 5º)': '3',
    'Básica secundaria (6º - 9º)': '4', 'Media (10º - 13º)': '5',
    'Técnico sin título': '6', 'Técnico con título': '7',
    'Tecnológico sin título': '8', 'Tecnológico con título': '9',
    'Universitario sin título': '10', 'Universitario con título': '11',
    'Postgrado sin título': '12', 'Postgrado con título': '13',
}

def categorizar_edad(edad):
    if pd.isna(edad):
        return None
    if 15 <= edad <= 18:
        return '15 a 18 años'
    elif 19 <= edad <= 26:
        return '19-26_Joven_Adulto'
    elif 27 <= edad <= 39:
        return '27-39_Adulto_Joven'
    elif 40 <= edad <= 59:
        return '40-59_Adulto_Medio'
    elif edad >= 60:
        return '60+_Adulto_Mayor'
    return None

def localizar_csv_dane(nombre_base):
    """Busca un módulo CSV del DANE en ./datos/ o en la carpeta raíz (insensible a mayúsculas)."""
    carpetas = [os.path.join(RUTA_DATOS, 'datos'), RUTA_DATOS]
    objetivo = nombre_base.lower()
    for carp in carpetas:
        if os.path.isdir(carp):
            for fname in os.listdir(carp):
                if fname.lower() == objetivo:
                    return os.path.join(carp, fname)
    raise FileNotFoundError(
        f'No se encontró el módulo DANE "{nombre_base}" en {carpetas}. '
        'Descárguelo del catálogo 861 del DANE: https://microdatos.dane.gov.co/index.php/catalog/861'
    )

def consolidar_desde_modulos_dane():
    """Consolida los 7 módulos oficiales de la ECV 2024 y genera base_final_embedings.csv."""
    print('=== CONSOLIDACIÓN DESDE MÓDULOS CRUDOS ECV 2024 (DANE) ===')
    datos_vivienda = pd.read_csv(localizar_csv_dane('Datos de la vivienda.csv'), sep=';')
    tenencia       = pd.read_csv(localizar_csv_dane('Condiciones de vida del hogar y tenencia de bienes.csv'), sep=';')
    salud          = pd.read_csv(localizar_csv_dane('Salud.csv'), sep=';')
    composicion    = pd.read_csv(localizar_csv_dane('Características y composición del hogar.csv'), sep=';')
    educacion      = pd.read_csv(localizar_csv_dane('Educación.csv'), sep=';')
    servicios      = pd.read_csv(localizar_csv_dane('Servicios del hogar.csv'), sep=';')
    fuerza         = pd.read_csv(localizar_csv_dane('Fuerza de trabajo.csv'), sep=';')

    # 1. Ajuste de saltos lógicos (si existe Diccionario_datos_ENCV2024.xlsx)
    dicc_path = os.path.join(RUTA_DATOS, 'Diccionario_datos_ENCV2024.xlsx')
    if os.path.exists(dicc_path):
        print(f'1. Aplicando saltos lógicos desde: {dicc_path}')
        ajuste = pd.read_excel(dicc_path, sheet_name='ajuste').rename(columns={'Id. de la variable': 'variable'})
        ajuste['activador'] = ajuste['activador'].astype(str).str.strip()
        ajuste['tipo_variable'] = ajuste['tipo_variable'].astype(str).str.strip().str.lower()
        bases = {
            'SALUD': salud, 'TENENCIA': tenencia,
            'CARACTERISTICAS Y COMPOSICIÓN DEL HOGAR': composicion,
            'EDUCACIÓN': educacion, 'SERVICIOS DEL HOGAR': servicios,
            'DATOS DE LA VIVIENDA': datos_vivienda, 'FUERZA DE TRABAJO': fuerza,
        }
        ajuste_filtrado = ajuste[ajuste['activador'].notna() & (ajuste['activador'] != '')]
        for _, fila in ajuste_filtrado.iterrows():
            var, base_nm = fila['variable'], fila['base']
            activador = str(fila['activador']).strip()
            tipo_var = str(fila.get('tipo_variable', '')).strip().lower()
            df_mod = bases.get(base_nm)
            if df_mod is None or var not in df_mod or activador.lower() == 'self' or '=' not in activador:
                continue
            col_act, valor_esp = [x.strip() for x in activador.split('=', 1)]
            if col_act not in df_mod.columns:
                continue
            mask = df_mod[col_act].astype(str) != valor_esp
            if tipo_var == 'float':
                df_mod.loc[mask, var] = np.nan
            elif tipo_var == 'category':
                df_mod[var] = df_mod[var].astype('category')
                if 'no aplica' not in df_mod[var].cat.categories:
                    df_mod[var] = df_mod[var].cat.add_categories(['no aplica'])
                df_mod.loc[mask, var] = 'no aplica'
    else:
        print('1. Nota: Diccionario_datos_ENCV2024.xlsx no encontrado; se continúa sin tabla de saltos.')

    # 2. Renombre estandarizado de columnas en los 7 módulos
    print('2. Renombrando variables de los 7 módulos oficiales...')
    # --- Renombre módulo (celda 4) ---
    #tipos base hogares

    datos_vivienda.rename(columns={
        'CANT_HOG_COMPLETOS': 'CANT_HOG_COMPLETOS',
        'CANT_HOGARES_VIVIENDA': 'CANT_HOGARES_VIVIENDA',
        'CLASE': 'CLASE',
        'P3156': 'tiene_anden',
        'P1070': 'tipo_vivienda',
        'P4005': 'material_paredes',
        'P4015': 'material_pisos',
        'P4567': 'material_techo',
        'P8520': 'servicios_disponibles:',
        'P8520S1': 'tiene_energia',
        'P8520S1A1': 'estrato_tarifa',
        'P8520S5': 'tiene_acueducto',
        'P8520S3': 'tiene_alcantarillado',
        'P8520S4': 'tiene_recoleccion_basura',
        'P8520S4A1': 'frecuencia_basura',
        'P4065': 'evento_natural_afecto:',
        'P4065S1': 'afectado_inundacion',
        'P4065S2': 'afectado_avalancha',
        'P4065S3': 'afectado_hundimiento',
        'P4065S4': 'afectado_vendaval',
        'P4065S5': 'afectado_sismo',
        'P5661': 'problemas_sector:',
        'P5661S1': 'ruido_exterior',
        'P5661S2': 'malos_olores',
        'P5661S3': 'basura_calles',
        'P5661S4': 'contaminacion_aire',
        'P5661S9': 'contaminacion_agua',
        'P5661S5': 'invasion_espacio_publico',
        'P5661S6': 'animales_molestos',
        'P5661S7': 'insectos_roedores',
        'P3157': 'problemas_humedad:',
        'P3157S1': 'pintura_soplada',
        'P3157S2': 'manchas_humedad',
        'P3157S3': 'presencia_moho',
        'P3157S4': 'cambio_apariencia_superficies',
        'P70': 'cuantos_hogares_preparan_alimentos'
    }, inplace=True)


    # --- Renombre módulo (celda 6) ---
    #Condiciones de vida del hogar y tenencia de bienes

    tenencia.rename(columns={
        'P1079': 'quien_contesta_capitulo',
        'P9010': 'percepcion_seguridad_barrio',
        'P9025': 'victima_eventos_violentos',
        'P9025S1': 'victima_atraco_robo',
        'P9025S2': 'victima_otro_hecho_violento',
        'P5230': 'autopercepcion_pobreza',
        'P9090': 'ingresos_cubren_gastos',
        'P784': 'hogar_recibio_subsidio;',
        'P784S1': 'subsidio_familias_accion',
        'P784S1A1': 'miembros_subsidio_familias_accion',
        'P784S1A2': 'valor_subsidio_familias_accion',
        'P784S2': 'subsidio_colombia_mayor',
        'P784S2A1': 'miembros_subsidio_colombia_mayor',
        'P784S2A2': 'valor_subsidio_colombia_mayor',
        'P784S5': 'subsidio_ingreso_solidario',
        'P784S5A1': 'miembros_subsidio_ingreso_solidario',
        'P784S5A2': 'valor_subsidio_ingreso_solidario',
        'P784S6': 'devolucion_iva',
        'P784S6A1': 'miembros_subsidio_devolucion_iva',
        'P784S6A2': 'valor_subsidio_devolucion_iva',
        'P784S4': 'subsidio_otro_programa',
        'P784S4A1': 'miembros_subsidio_otro_programa',
        'P784S4A2': 'nombre_del_subsidio',
        'P784S4A3': 'cuantos_miembros_recibieron',
        'P784S4A4': 'valor_subsidio_otro',
        'P1072': 'arroz_consumido_libras',
        'P1072S1': 'arroz_libras',
        'P1072S2': 'arroz_gramos',
        'P1077': 'el_hogar_tiene:',
        'P1077S1': 'tiene_lavadora',
        'P1077S2': 'tiene_nevera',
        'P1077S3': 'tiene_estufa',
        'P1077S6': 'tiene_calentador',
        'P1077S27': 'tiene_plancha',
        'P1077S10': 'tiene_sonido',
        'P1077S28': 'tiene_plataformas_streaming',
        'P1077S7': 'tiene_tv_convencional',
        'P1077S8': 'tiene_tv_plana',
        'P1077S11': 'tiene_aire_acondicionado',
        'P1077S12': 'tiene_ventilador',
        'P1077S14': 'tiene_consola_juegos',
        'P1077S15': 'tiene_carro',
        'P1077S15A1': 'cantidad_carros',
        'P1077S16': 'tiene_moto',
        'P1077S16A1': 'cantidad_motos',
        'P1077S17': 'tiene_bicicleta',
        'P1077S30': 'tiene_patineta_electrica',
        'P1077S18': 'tiene_finca_recreo',
        'P1077S21': 'tiene_pc_escritorio',
        'P1077S21A1': 'cantidad_pc_escritorio',
        'P1077S22': 'tiene_pc_portatil',
        'P1077S22A1': 'cantidad_pc_portatil',
        'P1077S23': 'tiene_tableta',
        'P1077S23A1': 'cantidad_tabletas',
        'P1076': 'razon_no_tiene_pc',
        'P1075': 'tiene_internet',
        'P1075S1': 'internet_fijo',
        'P1075S2': 'internet_movil',
        'P3199': 'pagan_internet_fijo',
        'P1074': 'razon_no_internet',
        'P795': 'servicios_tv:',
        'P795S1': 'usa_senal_abierta',
        'P795S1A1': 'senal_abierta_analogica',
        'P795S1A2': 'senal_abierta_tdt',
        'P795S2': 'tv_cable',
        'P795S3': 'tv_satelital',
        'P795S4': 'tv_iptv',
        'P1913': 'tiempo_servicios_caminando:',
        'P1913S1': 'tiempo_transporte_publico',
        'P1913S2': 'tiempo_establecimiento_educativo',
        'P1913S3': 'tiempo_hospital',
        'P1913S10': 'tiempo_supermercado',
        'P1913S9': 'tiempo_plaza_mercado',
        'P1913S5': 'tiempo_estacion_policia',
        'P1913S6': 'tiempo_drogueria',
        'P1913S7': 'tiempo_parque',
        'P1913S11': 'tiempo_centro_cultural',
        'P1913S12': 'tiempo_espacio_deportivo',
        'P1913S8': 'tiempo_banco',
        'P1913S13': 'tiempo_centro_acopio',
        'P3202': 'eventos_economicos_adversos:',
        'P3202S1': 'evento_jefe_perdio_empleo',
        'P3202S2': 'evento_conyuge_perdio_empleo',
        'P3202S3': 'evento_otro_perdio_empleo',
        'P3202S4': 'evento_cerro_negocio',
        'P3202S5': 'evento_no_pudo_vender',
        'P3202S6': 'evento_retraso_jardin',
        'P3202S7': 'evento_no_pago_universidad',
        'P3202S8': 'evento_retraso_vivienda',
        'P3202S9': 'evento_retraso_admin',
        'P3202S10': 'evento_retraso_servicios',
        'P3202S11': 'evento_retraso_impuestos',
        'P3202S12': 'evento_ninguno',
        'P3203': 'medidas_afrontar_eventos:',
        'P3203S1': 'medida_empezaron_a_trabajar',
        'P3203S2': 'medida_nueva_fuente_ingreso',
        'P3203S3': 'medida_irse_con_familia',
        'P3203S4': 'medida_usar_ahorros',
        'P3203S5': 'medida_se_endeudaron',
        'P3203S6': 'medida_vendieron_bienes',
        'P3203S7': 'medida_vendieron_vivienda',
        'P3203S8': 'medida_retiraron_ninos_colegio',
        'P3203S9': 'medida_retiraron_universidad',
        'P3203S10': 'medida_disminuyeron_alimentos',
        'P3203S11': 'medida_pedir_ayuda_gobierno',
        'P3203S12': 'medida_pedir_ayuda_vecinos',
        'P3203S13': 'medida_solicitar_subsidio',
        'P3203S14': 'medida_otra',
        'P3353': 'percepcion_situacion_economica_actual',
        'P3354': 'expectativa_situacion_economica',
        'P3355': 'percepcion_situacion_pais',
        'P3356': 'expectativa_situacion_pais',
        'P3357': 'posibilidad_compras_basicas',
        'P3358': 'posibilidad_compras_bienes',
        'P3516': 'escala_inseguridad_alimentaria:',
        'P3516S1': 'inseguridad_alimentaria_preocupacion',
        'P3516S2': 'inseguridad_alimentaria_no_saludable',
        'P3516S3': 'inseguridad_alimentaria_poca_variedad',
        'P3516S4': 'inseguridad_alimentaria_salto_comida',
        'P3516S5': 'inseguridad_alimentaria_comio_menos',
        'P3516S6': 'inseguridad_alimentaria_sin_alimentos',
        'P3516S7': 'inseguridad_alimentaria_con_hambre',
        'P3516S8': 'inseguridad_alimentaria_dia_sin_comer'   
    }, inplace=True)



    # --- Renombre módulo (celda 8) ---

    salud.rename(columns={
        'P6090': 'afiliado_eps',
        'P768': 'razon_no_afiliado',
        'P6100': 'regimen_afiliacion',
        'P6115': 'quien_paga_afiliacion',
        'P5669': 'de_quien_es_beneficiario',
        'P5669S1': 'numero_de_orden',
        'P8551': 'valor_pago_descuento_salud',
        'P3511': 'ubicacion_entidad_atiende',
        'P3511S1': 'entidad_departamento',
        'P3511S2': 'entidad_municipio',
        'P6181': 'en_general_la_calidad_del_servicios_es',
        'P798': 'aspecto_que_influye_calificacion',
        'P799': 'segutos_voluntarios',
        'P799S1': 'poliza_hospitalizacion',
        'P799S2': 'medicina_prepagada',
        'P799S3': 'plan_complementario',
        'P799S4': 'seguro_estudiantil',
        'P799S5': 'otro_seguros',
        'P799S5': 'otro_seguros',
        'P3176': 'valor_pago_seguros_voluntarios',
        'P6127': 'estado_salud_general',
        'P1930': 'diagnosticado_enfermedad_cronica',
        'P1930S1': 'tratamiento_dicha_enfermedad',
        'P1699': 'consulta_prevencion_al_año',
        'P1699S1': 'consulta_general_al_año',
        'P1699S2': 'consulta_odontologia_al_año',
        'P1699S3': 'consulta_mediciona_especializada_al_año',
        'P1699S4': 'consulta_mediciona_alternativa_al_año',
        'P1699S5': 'consulta_psicologia',
        'P1906': 'dificultadad_realizar_actividades',
        'P1906S1': 'oir_sin_audifonos',
        'P1906S2': 'hablar_convensar',
        'P1906S3': 'ver_aun_gafas',
        'P1906S4': 'mover_cuerpo',
        'P1906S5': 'agarrar_objetos',
        'P1906S6': 'tomar_decisiones_solo',
        'P1906S7': 'comer_vestirse_bañarse_solo',
        'P1906S8': 'relacionarse_con_otras_personas',
        'P1908': 'dificultad_ocacionada_por',
        'P1908S1': 'oir_sin_audifonos_por',
        'P1908S2': 'hablar_convensar_por',
        'P1908S3': 'ver_aun_gafas_por',
        'P1908S4': 'mover_cuerpo_por',
        'P1908S5': 'agarrar_objetos_por',
        'P1908S6': 'tomar_decisiones_solo_por',
        'P1908S7': 'comer_vestirse_bañarse_solo_por',
        'P1908S8': 'relacionarse_con_otras_personas_por',
        'P1909': 'cuenta_con_para_esas_dificultades:',
        'P1909S1': 'gafas_lentes_programas_perro_otro_otros',
        'P1909S2': 'baston_siiladeruedas_muletas',
        'P1909S3': 'audifonosmedicados_inplantescocleares',
        'P1909S4': 'ayuda_de_otras_personas',
        'P1909S5': 'medicamentos_terapias',
        'P1909S6': 'medicina_ancentral',
        'P6126': 'quien_se_ocupa_del_cuidado',
        'P6126S1': 'orden_cuidador',
        'P6126S2': 'sexo_del_cuidador',
        'P6126S3': 'abandono_trabajo_cuidador',
        'P5665': 'enfermedad_accidente_sin_hospitalizacion',
        'P6134': 'dias_sin_actividad_por_salud',
        'P8563': 'que_hizo_para_tratarse',
        'P1092': 'acudio_urgencias',
        'P8573': 'urgencias_soluciono_problema',
        'P8575': 'razon_no_recibio_atencion_urgencias',
        'P8577': 'tiempo_para_ser_atendido',
        'P770': 'atendido_por_en_urgencias',
        'P6153': 'razon_principal_no_acudio_urgencias',
        'P6199': 'dias_espera_solicitud_consulta',
        'P6199S1': 'numero_dias',
        'P6145': 'remitido_especialista',
        'P8554': 'calidad_prestacion_servicio_salud',
        'P801': 'que_influyo_en_su_percepcion',
        'P8556': 'fuentes_cubrir_costos_de_atencion',
        'P8556S1': 'eps',
        'P8556S2': 'plan_voluntario',
        'P8556S4': 'soat',
        'P8556S5': 'alcaldia_secretaria_salud',
        'P8556S6': 'recursos_propios',
        'P8556S9': 'recursos_ajenos',
        'P8556S10': 'no_requirio_pago',
        'P6147': 'formulacion_medicamentos',
        'P6148': 'le_entregaron_medicamentos',
        'P6149': 'por_que_no_le_entregaron_medicamentos',
        'V158': 'durante_30_dias_pago:',
        'P3178': 'consulta_medica_especialista',
        'P3178S1': 'consulta_medica_especialista_eps',
        'P3178S1A1': 'valor_a_traves_eps',
        'P3178S2': 'consulta_medica_especialista_particular',
        'P3178S2A1': 'valor_a_particular',
        'P3178S3': 'consulta_medica_especialista_plan_voluntario',
        'P3178S3A1': 'valor_a_traves_plan_voluntario',
        'P3179': 'durante_30_dias_pago_odontologo:',
        'P3179S1': 'consulta_odontologo_eps',
        'P3179S1A1': 'valor_odontologo_eps',
        'P3179S2': 'consulta_odontologo_prepagada',
        'P3179S2A1':  'valor_odontologo_prepagada',
        'P3179S3': 'consulta_plan_voluntario',
        'P3179S3A1': 'valor_plan_voluntario',
        'P3181': 'vacunas',
        'P3181S1': 'valor_vacunas',
        'P3182': 'formulas_medicas_consumidas_regular',
        'P3182S1': 'valor_formulas_medicas_consumidas_regular',
        'P3183': 'laboratorio_rx',
        'P3183S1': 'valor_laboratorio_rx',
        'P3184': 'rehabilitacion_incapacidad',
        'P3184S1': 'valor_rehabilitacion_incapacidad',
        'P3185': 'terapias_alternativas',
        'P3185S1': 'valor_terapias_alternativas',
        'P3186': 'transporte_ir_al_sitio_atencion',
        'P3186S1': 'valor_transporte_ir_al_sitio_atencion',  
        'P31869': 'alcohol_gel_desinfectante',
        'P31869S1': 'valor_alcohol_gel_desinfectante', 
        'P318610': 'algodon_gasas_curas_tapabocas',
        'P318610S1': 'valor_algodon_gasas_curas_tapabocas',
        'P3187': 'durante_12_meses_pago_elementos:',
        'P3187S1': 'lentes_audifonos_ortopedicos',
        'P3187S2': 'valor_lentes_audifonos_ortopedicos',
        'P3188': 'cirugias_procedimientos_ambulatorios:',
        'P3188S1': 'a_traves_eps_procedimientos', 
        'P3188S1A1': 'valor_cirugias_procedimientos_ambulatorios_eps',
        'P3188S2': 'a_traves_particular_procedimientos', 
        'P3188S2A1': 'valor_cirugias_procedimientos_ambulatorios_particular',
        'P3188S3': 'a_traves_plan_voluntario_procedimientos', 
        'P3188S3A1': 'valor_cirugias_procedimientos_ambulatorios_plan_voluntario',
        'P3008': 'fuma_vapea',
        'P3008S1': 'cigarrillo_tabaco',
        'P3008S2': 'vapeador',
        'P3008S1A1': 'frecuencia_cigarrillos',
        'P3008S1A2': 'cuantos_cigarrillos_dia',
        'P1707': 'consume_bebidas_azucaradas',
        'P1707S1': 'frecuencua_consumo_bebidas_azucaradas',
        'P3003': 'consume_paquetes',
        'P3003S1': 'frecuencia_consumo_paquetes',
        'P6133': '12_estuvo_hospitalizado',
        'P8560': 'fuentes_cubrir_hospitalizacion:',
        'P8560S1': 'fuentes_cubrir_hospitalizacion_eps',
        'P8560S2': 'fuentes_cubrir_hospitalizacion_prepagada',
        'P8560S3': 'fuentes_cubrir_hospitalizacion_soat',
        'P8560S4': 'fuentes_cubrir_hospitalizacion_secretaria',
        'P8560S5': 'fuentes_cubrir_hospitalizacion_recursos_propios',
        'P3189': 'cuanto_pago_hospitalizacion:',
        'P3189S1': 'a_traves_eps_hospitalizacion',
        'P3189S1A1' : 'valor_a_traves_eps_hospitalizacion',
        'P3189S2': 'cuanto_pago_hospitalizacion_prepagadas',
        'P3189S2A1': 'valor_particular_plan_complementario',
        'P8561': 'consideracion_calidad_servicios',
        'P3335': 'ha_estado_embarazada',
        'P3335S1': 'hijos_vivos',
        'P3335S1A1': 'edad_primer_hijo',
        'P8584': 'embarazada_actualmente',
        'P5694': 'asiste_control_prenatal',
        'P5452': 'vacunacion_completa',
        'P6161': 'valoracion_crecimiento_y_desarrollo',
        'P1089': 'razon_no_valoracion_crecimiento_y_desarrollo'
    }, inplace=True)


    # --- Renombre módulo (celda 10) ---
    #Composición del hogar

    composicion.rename(columns={
        'P6016': 'orden_informante',
        'P1894': 'tipo_documento',
        'P6020': 'sexo_nacimiento',
        'P6034': 'fecha_nacimiento',
        'P6040': 'edad',
        'P6051': 'parentesco_con_jefe',
        'P5502': 'estado_conyugal',
        'P6071': 'conyuge_en_hogar',
        'P6071S1': 'orden_conyuge',
        'P756': 'lugar_nacimiento',
        'P756S1': 'depto_nacimiento',
        'P756S2': 'municipio_nacimiento',
        'P756S3': 'pais_nacimiento',
        'P3510': 'nacionalidad',
        'P3510S1': 'nacionalidades_adicionales:',
        'P3510S1A1': 'nacionalidad_usa',
        'P3510S1A2': 'nacionalidad_espana',
        'P3510S1A3': 'nacionalidad_venezuela',
        'P3510S1A4': 'nacionalidad_ecuador',
        'P3510S1A5': 'nacionalidad_panama',
        'P3510S1A6': 'nacionalidad_peru',
        'P3510S1A7': 'nacionalidad_costarica',
        'P3510S1A8': 'nacionalidad_argentina',
        'P3510S1A9': 'nacionalidad_francia',
        'P3510S1A10': 'nacionalidad_italia',
        'P3510S1A11': 'nacionalidad_otra',
        'P3510S2': 'nacionalidad_sin_colombia',
        'P3510S2A1': 'nacionalidad_sincol_usa',
        'P3510S2A2': 'nacionalidad_sincol_espana',
        'P3510S2A3': 'nacionalidad_sincol_venezuela',
        'P3510S2A4': 'nacionalidad_sincol_ecuador',
        'P3510S2A5': 'nacionalidad_sincol_panama',
        'P3510S2A6': 'nacionalidad_sincol_peru',
        'P3510S2A7': 'nacionalidad_sincol_costarica',
        'P3510S2A8': 'nacionalidad_sincol_argentina',
        'P3510S2A9': 'nacionalidad_sincol_francia',
        'P3510S2A10': 'nacionalidad_sincol_italia',
        'P3510S2A11': 'nacionalidad_sincol_otra',
        'P6074': 'siempre_ha_vivido_municipio',
        'P755': 'reside_actualmente_colombia',
        'P755S1': 'depto_residencia_anterior',
        'P755S2': 'municipio_residencia_anterior',
        'P755S3': 'pais_residencia_anterior',
        'P754': 'zona_vivencia_hace_5_anios',
        'P753': 'lugar_vivencia_hace_12_meses',
        'P753S1': 'departamento_vivencia_12_meses',
        'P753S2': 'municipio_vivencia_12_meses',
        'P753S3': 'pais_vivencia_12_meses',
        'P752': 'zona_vivencia_hace_12_meses',
        'P1662': 'motivo_cambio_residencia',
        'P6081': 'padre_vive_hogar',
        'P6081S1': 'orden_padre_vive_hogar',
        'P6087': 'educacion_padre',
        'P6083': 'madre_vive_hogar',
        'P6083S1': 'orden_madre_vive_hogar',
        'P6088': 'educacion_madre',
        'P6080': 'autor_reconocimiento_etnico',
        'P5667': 'pueblo_indigena_pertenece',
        'P2057': 'se_identifica_campesino',
        'P2059': 'fue_campesino_alguna_vez',
        'P2061': 'comunidad_es_campesina',
        'P1895': 'satisfaccion_vida',
        'P1896': 'satisfaccion_ingresos',
        'P1897': 'satisfaccion_salud',
        'P1898': 'satisfaccion_seguridad',
        'P1899': 'satisfaccion_trabajo',
        'P3175': 'satisfaccion_tiempo_libre',
        'P1901': 'felicidad_ayer',
        'P1903': 'preocupacion_ayer',
        'P1904': 'tristeza_ayer',
        'P1905': 'vida_vale_la_pena',
        'P1927': 'escalera_situacion_actual',
        'P3038': 'orientacion_afectiva',
        'P3039': 'se_reconoce_como'
    }, inplace=True)


    # --- Renombre módulo (celda 12) ---

    #educacion
    educacion.rename(columns={
       'P6160': 'sabe_leer_escribir',
        'P8586': 'actualmente_estudia',
        'P6218': 'razon_no_estudia',
        'P8587': 'nivel_educativo_alcanzado',
        'P8587S1': 'grado_aprobado',
        'P6211': 'anios_estudio_superior_aprobados_1',
        'P1088': 'nivel_educativo_actual',
        'P1088S1': 'grado_actual',
        'P6216': 'anios_estudio_superior_aprobados_2',
        'P5673': 'establecimiento_oficial',
        'P5674': 'tipo_no_oficial',
        'P1101': 'jornada_estudio',
        'P3336': 'modalidad_estudio:',
        'P3336S1': 'estudio_presencial',
        'P3336S2': 'estudio_virtual',
        'P3336S3': 'estudio_alternancia',
        'P3336S7': 'estudio_otro',
        'P3514': 'establecimiento_ubicacion',
        'P3514S1': 'establecimiento_departamento',
        'P3514S2': 'establecimiento_municipio',
        'P6223': 'establecimiento_zona',
        'P4693': 'medio_transporte_estudio',
        'P6167': 'tiempo_transporte_minutos',
        'P6180': 'recibe_alimentos_plantel',
        'P6180S1': 'valor_diario_alimento',
        'P6180S2': 'valor_estimado_externo_alimento',
        'P3337': 'comunicacion_maestros',
        'P3339': 'medio_comunicacion_maestros:',
        'P3339s1': 'mensaje_texto',
        'P3339s2': 'correo_electronico',
        'P3339s3': 'telefono_llamadas',
        'P3339s4': 'aplicaciones_en_linea',
        'P3339s5': 'whatsapp',
        'P3339s7': 'personalmente',
        'P3339s6': 'otro',
        'P3341': 'pago_matricula',
        'P3341S1': 'valor_pago_matricula',
        'P3342': 'pago_uniformes',
        'P3342S1': 'valor_pago_uniformes',
        'P3343': 'pago_utiles',
        'P3343S1': 'valor_pago_utiles',
        'P3344': 'paga_pension',
        'P3344S1': 'valor_pago_pension',
        'P6225': 'actualmente_alfabetizacion',
        'P8516': 'asistencia_jardin_ninos',
        'P3004S1': 'actividad_hace_tareas',
        'P3004S2': 'actividad_apoya_en_el_hogar',
        'P3004S3': 'actividad_deporte',
        'P3004S4': 'actividad_grupo_estudio',
        'P3004S5': 'actividad_parque',
        'P3004S6': 'actividad_lee_libros',
        'P3004S7': 'actividad_juega',
        'P3004S8': 'actividad_ninguna',
        'P783': 'educacion_cuida',
        'P3339': 'usa_medios_comunicacion_docentes',
        'P3339S1': 'comunicacion_mensaje_texto',
        'P3339S2': 'comunicacion_llamada_voz',
        'P3339S3': 'comunicacion_llamada_video',
        'P3339S4': 'comunicacion_plataforma_virtual',
        'P3339S5': 'comunicacion_radio_tv',
        'P3339S6': 'comunicacion_visita_directa',
        'P3339S7': 'comunicacion_otro',
        'P3339S8': 'comunicacion_ninguno',
        'P3340': 'frecuencia_actividades_escolares',
        'P3345': 'paga_transporte',
        'P3345S1': 'valor_transporte',
        'P3346': 'paga_alimentacion_colegio',
        'P3346S1': 'valor_alimentacion_colegio',
        'P3347': 'gasto_utlies_mes_pasado',
        'P3347S1': 'valor_gasto_utiles_mes_pasado',
        'P3348': 'pago_bingos_salidas_pedagogicas',
        'P3348S1': 'valor_bingos_salidas_pedagogicas',
        'P8610': 'recibio_beca',
        'P8610S1': 'valor_beca',
        'P8610S2': 'freciencia_beca',
        'P6229': 'de_quien_recibio_beca',
        'P8612': 'recibio_subsidio_estudio',
        'P8612S1': 'valor_subsidio_estudio',
        'P8612S2': 'frecuencia_subsidio_estudio',
        'P6238': 'de_quien_recibio_subsidio_estudio',
        'P8614': 'recibio_credito_educativo',
        'P8614S1': 'valor_credito_educativo',
        'P8614S2': 'frecuencia_credito_educativo',
        'P6202': 'quien_concedio_credito',
        'P781': 'con_quien_permanece_despues_del_colegio',
        'P781S1': 'nro_orden_persona_permanece',
        'P781S2': 'sexo_persona_permanece',
        'P782': 'edad_persona_cuida',
        'P783': 'nivel_educativo_persona_cuida',
        'P3004': 'actividades_fuera_jornada_escolar:',
        'P3004s1': 'talleres_artisticos',
        'P3004s2': 'talleres_de_ciencia_tecnologia',
        'P3004s3': 'cursos_deportivos',
        'P3004s4': 'grupos_estudio',
        'P3004s5': 'va_al_parque',
        'P3004s6': 'lee_libros',
        'P3004s7': 'juega',
        'P3004s8': 'ninguna_anterior'
    }, inplace=True)


    # --- Renombre módulo (celda 14) ---
    #Servicios de la vivienda


    servicios.rename(columns={
        'P5000': 'cuartos_totales',
        'P5010': 'cuartos_dormir',
        'P791': 'pagan_electricidad',
        'P5018': 'valor_pagado_electricidad',
        'P5018S1': 'meses_pagados_electricidad',
        'P5018S2': 'valor_confirmado_electricidad',
        'P5666': 'tiene_gas_natural',
        'P3162': 'pagan_gas_natural',
        'P3163': 'valor_pagado_gas',
        'P3163S1': 'meses_pagados_gas',
        'P3163S2': 'valor_confirmado_gas',
        'P8526': 'tipo_servicio_sanitario',
        'P3164': 'quien_mantiene_sanitario',
        'P5022': 'ubicacion_sanitario',
        'P5024': 'cantidad_sanitarios',
        'P5030': 'sanitario_hogar_es',
        'P5032': 'pagan_alcantarillado',
        'P5034': 'valor_pagado_alcantarillado',
        'P5034S1': 'meses_pagados_alcantarillado',
        'P5034S2': 'valor_confirmado_alcantarillado',
        'P1892': 'hogar_tiene_elementos_basicos:',
        'P1892S1': 'tiene_lavamanos',
        'P1892S2': 'tiene_lavadero',
        'P1892S3': 'tiene_lavaplatos',
        'P1892S4': 'ninguno_basicos',
        'P3165': 'practica_limpieza_manos',
        'P5041': 'eliminacion_basura',
        'P5038': 'pagan_recoleccion_basura',
        'P5044': 'valor_pagado_basura',
        'P5044S1': 'meses_pagados_basura',
        'P5044S2': 'valor_confirmado_basura',
        'P5046': 'clasifican_basura',
        'P5046S1': 'tipo_material_clasificado:',
        'P5046S1A1': 'clasifican_organicos',
        'P5046S1A2': 'clasifican_vidrio',
        'P5046S1A3': 'clasifican_papel_carton',
        'P5046S1A4': 'clasifican_plastico',
        'P5046S1A5': 'clasifican_pilas',
        'P5046S1A6': 'clasifican_envases',
        'P5046S1A7': 'clasifican_medicamentos',
        'P5012': 'practicas_ahorro:',
        'P5012S1': 'bombillas_bajo_consumo',
        'P5012S2': 'apagan_luces',
        'P5012S3': 'planchar_eficiente',
        'P5012S8': 'desconectan_aparatos',
        'P5012S4': 'reutilizan_agua',
        'P5012S5': 'recolectan_agua_lluvia',
        'P5012S6': 'tanque_bajo_consumo',
        'P5012S7': 'economizadores_agua',
        'P792': 'pagan_acueducto',
        'P5067': 'valor_pagado_acueducto',
        'P5067S1': 'meses_pagados_acueducto',
        'P5067S2': 'valor_confirmado_acueducto',
        'P8530': 'fuente_agua_alimentos',
        'P5047': 'agua_24horas',
        'P3166': 'agua_suficiente',
        'P3167': 'ubicacion_suministro_agua',
        'P3168': 'tiempo_recoleccion_agua',
        'P5069': 'tratamiento_agua_beber',
        'P764': 'lugar_preparacion_alimentos',
        'P8534': 'tiene_cocina',
        'P3169': 'espacios_con_ventilacion:',
        'P3169S1': 'ventilacion_sala',
        'P3169S2': 'ventilacion_cuartos',
        'P3169S3': 'ventilacion_banos',
        'P3169S4': 'ventilacion_cocina',
        'P8536': 'combustible_principal_cocina',
        'P8540': 'valor_pagado_combustible',
        'P8540S1': 'valor_confirmado_combustible',
        'P3171': 'actividad_productiva_en_hogar',
        'P3172': 'tipo_actividad_productiva:',
        'P3172S1': 'actividad_comercio',
        'P3172S2': 'actividad_industrial',
        'P3172S3': 'actividad_servicios',
        'P3172S4': 'actividad_agropecuaria',
        'P3173': 'afectado_evento_climatico',
        'P3174': 'tipo_afectacion_climatica',
        'P3174S1': 'afectacion_disponibilidad_agua',
        'P3174S2': 'afectacion_enfermedades_tropicales',
        'P3174S3': 'afectacion_enfermedades_respiratorias',
        'P3174S4': 'afectacion_perdida_cultivos',
        'P3174S5': 'afectacion_erosion_suelos',
        'I_HOGAR': 'ingreso_mensual_hogar',
        'I_UGASTO': 'ingreso_mensual_unidad_gasto',
        'PERCAPITA': 'ingreso_per_capita',
        'I_OU': 'ingreso_mensual_otra_unidad',
        'CANT_PERSONAS_HOGAR': 'cantidad_personas_hogar'
    }, inplace=True)


    # --- Renombre módulo (celda 16) ---
    #Fuerza de trabajo 


    fuerza.rename(columns={
        'P6230': 'orden_informante',
        'P6240': 'actividad_semana_pasada',
        'P6250': 'actividad_remunerada_semana_pasada',
        'P6260': 'tenia_trabajo_semana_pasada',
        'P6270': 'trabajo_sin_pago_semana_pasada',
        'P6280': 'busqueda_trabajo_ult_4_semanas',
        'P6300': 'desea_trabajo',
        'P6320': 'trabajo_12_meses',
        'P6330': 'busqueda_despues_ultimo_empleo',
        'P6340': 'busqueda_12_meses',
        'P6351': 'disponible_trabajo_semana_pasada',
        'P6370S2': 'ocupacion_actual_codigo',
        'P6390S2': 'actividad_empresa_actual',
        'P6435': 'tipo_trabajador',
        'P6440': 'tiene_contrato',
        'P6450': 'tipo_contrato',
        'P6460': 'duracion_contrato',
        'P6460S1': 'meses_contrato_fijo',
        'P6990': 'afiliado_arl',
        'P6426': 'meses_en_empresa',
        'P8622': 'empresa_proteccion_personal',
        'P8624': 'ingreso_mensual_empleo',
        'P6595': 'recibio_alimentos',
        'P6595S1': 'valor_alimentos',
        'P6605': 'recibio_vivienda',
        'P6605S1': 'valor_vivienda',
        'P6623': 'recibio_otro_especie',
        'P6623S1': 'valor_otro_especie',
        'P6615': 'transporte_empresa',
        'P6615S1': 'valor_transporte_empresa',
        'P8626': 'subsidio_alimentacion_dinero',
        'P8626S1': 'valor_subsidio_alimentacion',
        'P8628': 'auxilio_transporte_dinero',
        'P8628S1': 'valor_auxilio_transporte',
        'P8630': 'subsidio_familiar_dinero',
        'P8630S1': 'valor_subsidio_familiar',
        'P8631': 'primas_dinero',
        'P8631S1': 'valor_primas',
        'P1087': 'recibio_ingresos_ult_12_meses',
        'P1087S1': 'recibio_prima_servicios',
        'P1087S1A1': 'valor_prima_servicios',
        'P1087S2': 'recibio_prima_navidad',
        'P1087S2A1': 'valor_prima_navidad',
        'P1087S3': 'recibio_prima_vacaciones',
        'P1087S3A1': 'valor_prima_vacaciones',
        'P1087S4': 'recibio_bonificaciones',
        'P1087S4A1': 'valor_bonificaciones',
        'P1087S5': 'recibio_indemnizacion_accidentes',
        'P1087S5A1': 'valor_indemnizacion_accidentes',
        'P6750': 'ganancia_mensual_negocio',
        'P550': 'ganancia_12_meses_negocio',
        'P8632': 'personas_empresa',
        'P8634': 'lugar_trabajo_principal',
        'P3515': 'empresa_ubicacion_municipio',
        'P3515S1': 'empresa_departamento',
        'P3515S2': 'empresa_municipio',
        'P6885': 'medio_transporte_trabajo',
        'P6886': 'tiempo_traslado_trabajo',
        'P415': 'horas_trabaja_semana',
        'P416': 'horas_trabajo_semana_pasada',
        'P6830': 'razon_no_trabajo_total',
        'P3193': 'teletrabajo_ult_12_meses',
        'P3193S2': 'empresa_teletrabajo',
        'P3193S5': 'teletrabajo_razon_salud',
        'P3193S3': 'independiente_en_casa',
        'P3193S4': 'teletrabajo_otro',
        'P8636': 'empleo_secundario',
        'P8636S1': 'valor_empleo_secundario',
        'P7250': 'semanas_busqueda_trabajo',
        'P7310': 'primera_vez_busqueda',
        'P7270S2': 'ocupacion_buscada',
        'P8640': 'ingreso_trabajo_mes_pasado',
        'P8640S1': 'valor_ingreso_trabajo',
        'P6920': 'cotiza_fondo_pensiones',
        'P6935': 'tipo_fondo_pensiones',
        'P8642': 'recibio_pension',
        'P8642S1': 'valor_pension',
        'P8644': 'ingreso_sostenimiento_hijos',
        'P8644S1': 'valor_sostenimiento_hijos',
        'P8646': 'ingreso_arriendos',
        'P8646S1': 'valor_arriendos',
        'P8648': 'primas_pension',
        'P8648S1': 'valor_primas_pension',
        'P8650': 'ayudas_dinero_otroshogares',
        'P8650S1': 'origen_ayudas',
        'P8650S1A1': 'valor_ayudas',
        'P8652': 'ingreso_venta_propiedades',
        'P8652S1': 'valor_venta_propiedades',
        'P8654': 'ingreso_otros_conceptos',
        'P8654S1': 'valor_ingreso_otros',
        'P421S2': 'realizo_oficios_hogar',
        'P421S2A1': 'horas_oficios_hogar'
    }, inplace=True)


    # 3. Unión relacional de los 7 módulos (orden exacto de llaves DANE)
    print('3. Cruzando módulos de vivienda, hogar y personas...')
    servicios = servicios.drop(columns=['ORDEN', 'SECUENCIA_P', 'FEX_C'], errors='ignore')
    tenencia = tenencia.drop(columns=['ORDEN', 'SECUENCIA_P', 'FEX_C'], errors='ignore')
    datos_vivienda = datos_vivienda.drop(columns=['ORDEN', 'FEX_C', 'SECUENCIA_P'], errors='ignore')
    salud = salud.drop(columns=['ORDEN', 'FEX_C'], errors='ignore')
    educacion = educacion.drop(columns=['ORDEN', 'FEX_C'], errors='ignore')
    fuerza = fuerza.drop(columns=['ORDEN', 'FEX_C'], errors='ignore')

    vivienda_hogar = (
        datos_vivienda
        .merge(servicios, on=['DIRECTORIO', 'SECUENCIA_ENCUESTA'], how='left')
        .merge(tenencia, on=['DIRECTORIO', 'SECUENCIA_ENCUESTA'], how='left')
        .drop(columns=['SECUENCIA_ENCUESTA'], errors='ignore')
    )
    personas = composicion.merge(vivienda_hogar, on=['DIRECTORIO'], how='left')
    personas = personas.merge(salud, on=['DIRECTORIO', 'SECUENCIA_ENCUESTA', 'SECUENCIA_P'], how='left')
    personas = personas.merge(educacion, on=['DIRECTORIO', 'SECUENCIA_ENCUESTA', 'SECUENCIA_P'], how='left', validate='one_to_one')
    base_final = personas.merge(fuerza, on=['DIRECTORIO', 'SECUENCIA_ENCUESTA', 'SECUENCIA_P'], how='left', validate='one_to_one')

    # Quitar columnas completamente nulas y filtrar población con respuesta en satisfacción con la vida
    base_final = base_final.dropna(axis=1, how='all')
    base_final = base_final[base_final['satisfaccion_vida'].notna()].copy()
    print(f'  - Población con respuesta válida en satisfaccion_vida (0-10): {len(base_final):,} registros.')

    # 4. Construcción de variables derivadas clave
    for col in ['felicidad_ayer', 'vida_vale_la_pena', 'preocupacion_ayer', 'tristeza_ayer', 'escalera_situacion_actual', 'satisfaccion_vida']:
        if col in base_final.columns:
            base_final[col] = pd.to_numeric(base_final[col], errors='coerce')

    base_final['preocupacion_ayer_inv'] = 10.0 - base_final['preocupacion_ayer']
    base_final['tristeza_ayer_inv'] = 10.0 - base_final['tristeza_ayer']
    base_final['bienestar_experiencial'] = (
        base_final['felicidad_ayer'] + base_final['preocupacion_ayer_inv'] + base_final['tristeza_ayer_inv']
    ) / 3.0
    base_final['bienestar_experiencial_entero'] = base_final['bienestar_experiencial'].round(0)

    if 'edad' in base_final.columns:
        base_final['grupo_edad'] = base_final['edad'].apply(categorizar_edad)
    if 'ingreso_mensual_hogar' in base_final.columns:
        base_final['ingreso_total_log'] = np.log1p(
            pd.to_numeric(base_final['ingreso_mensual_hogar'], errors='coerce').clip(lower=0).fillna(0)
        )

    # Guardar base consolidada completa (conservando escala completa 0-10 en satisfaccion_vida)
    out_csv = os.path.join(RUTA_DATOS, 'base_final_embedings.csv')
    base_final.to_csv(out_csv, index=True)
    print(f'  - Guardada base consolidada en: {out_csv}')
    return base_final

def construir_validacion_final(df_base):
    """Construye y exporta validacion_final.xlsx con las etiquetas del bloque clásico."""
    out_xlsx = os.path.join(RUTA_DATOS, 'validacion_final.xlsx')
    print(f'Construyendo {out_xlsx} a partir de la base consolidada...')
    cols_clasicas = [
        'DIRECTORIO', 'SECUENCIA_P', 'ORDEN', 'FEX_C',
        'grupo_edad', 'sexo_nacimiento', 'P1_DEPARTAMENTO',
        'ingreso_total_log', 'nivel_educativo_alcanzado', 'estado_conyugal',
        'satisfaccion_salud', 'satisfaccion_trabajo', 'satisfaccion_vida',
        'bienestar_experiencial'
    ]
    df_val = df_base[[c for c in cols_clasicas if c in df_base.columns]].copy()

    if df_val['sexo_nacimiento'].dtype != object:
        df_val['sexo_nacimiento'] = df_val['sexo_nacimiento'].map(SEXO_MAP)
    if df_val['P1_DEPARTAMENTO'].dtype != object:
        df_val['P1_DEPARTAMENTO'] = df_val['P1_DEPARTAMENTO'].map(DANE_MAP)
    if 'nivel_educativo_alcanzado' in df_val.columns:
        df_val['nivel_educativo_alcanzado'] = (
            df_val['nivel_educativo_alcanzado']
            .replace(EDUCACION_INV_MAP)
            .fillna('missing')
            .astype(str)
        )
    if 'satisfaccion_trabajo' in df_val.columns:
        df_val['satisfaccion_ocupacion'] = df_val['satisfaccion_trabajo']

    df_val['satisfaccion_vida'] = df_val['satisfaccion_vida'].fillna(0.0)
    df_val.to_excel(out_xlsx, index=True)
    print(f'  - Guardado exitosamente: {out_xlsx} ({len(df_val):,} filas).')
    return df_val

def main():
    parser = argparse.ArgumentParser(description='Consolidación y auditoría ECV 2024 (DANE)')
    parser.add_argument('--reconstruir', action='store_true',
                        help='Forzar reconstrucción completa desde los 7 CSV crudos del DANE')
    args = parser.parse_args()

    print('=== 01_CONSOLIDACION_Y_DEPURACION_ECV2024.PY ===')
    csv_file = os.path.join(RUTA_DATOS, 'base_final_embedings.csv')
    xlsx_file = os.path.join(RUTA_DATOS, 'validacion_final.xlsx')

    if args.reconstruir or not os.path.exists(csv_file):
        base_unificada = consolidar_desde_modulos_dane()
        construir_validacion_final(base_unificada)
    else:
        print(f'1. Cargando base consolidada existente: {csv_file}')
        cols_necesarias = [
            'DIRECTORIO', 'SECUENCIA_P', 'ORDEN', 'FEX_C',
            'satisfaccion_vida', 'felicidad_ayer', 'preocupacion_ayer',
            'tristeza_ayer', 'preocupacion_ayer_inv', 'tristeza_ayer_inv',
            'ingreso_total_log', 'satisfaccion_salud', 'satisfaccion_trabajo',
            'sexo_nacimiento', 'grupo_edad', 'P1_DEPARTAMENTO',
            'nivel_educativo_alcanzado', 'estado_conyugal', 'bienestar_experiencial'
        ]
        base_unificada = pd.read_csv(csv_file, usecols=lambda c: c in cols_necesarias)
        print(f'  - Microdatos cargados: {len(base_unificada):,} observaciones.')
        if not os.path.exists(xlsx_file):
            construir_validacion_final(base_unificada)

    # Recuperación del valor 0 en satisfaccion_vida (escala oficial 0-10 del DANE)
    n_ceros = int(base_unificada['satisfaccion_vida'].isna().sum())
    if n_ceros > 0:
        base_unificada['satisfaccion_vida'] = base_unificada['satisfaccion_vida'].fillna(0.0)
        print(f'  - Recuperados {n_ceros:,} registros con valor 0 en satisfaccion_vida (escala 0-10).')

    print('2. Verificando llaves de hogar (DIRECTORIO + SECUENCIA_P) y persona (ORDEN)...')
    hogar_id = base_unificada['DIRECTORIO'].astype(str) + '_' + base_unificada['SECUENCIA_P'].astype(str)
    n_hogares = hogar_id.nunique()
    print(f'  - Clústeres de hogar: {n_hogares:,} hogares ({len(base_unificada) / n_hogares:.2f} personas/hogar).')
    if 'ORDEN' in base_unificada.columns:
        llave_p = hogar_id + '_' + base_unificada['ORDEN'].astype(str)
        print(f'  - Llaves únicas de persona: {llave_p.nunique():,}')

    print('3. Auditoría psicométrica del índice afectivo de 3 ítems...')
    preoc_inv = base_unificada['preocupacion_ayer_inv'] if 'preocupacion_ayer_inv' in base_unificada.columns else (10.0 - base_unificada['preocupacion_ayer'])
    trist_inv = base_unificada['tristeza_ayer_inv'] if 'tristeza_ayer_inv' in base_unificada.columns else (10.0 - base_unificada['tristeza_ayer'])
    base_unificada['afecto_puro'] = (base_unificada['felicidad_ayer'] + preoc_inv + trist_inv) / 3.0

    df_items = pd.DataFrame({'felicidad': base_unificada['felicidad_ayer'], 'no_preocupacion': preoc_inv, 'no_tristeza': trist_inv})
    k = df_items.shape[1]
    cronbach_alpha = (k / (k - 1.0)) * (1.0 - (df_items.var(axis=0, ddof=1).sum() / df_items.sum(axis=1).var(ddof=1)))
    corr_pearson = base_unificada[['afecto_puro', 'satisfaccion_vida']].corr(method='pearson').iloc[0, 1]
    corr_spearman = base_unificada[['afecto_puro', 'satisfaccion_vida']].corr(method='spearman').iloc[0, 1]
    print(f'  - Alfa de Cronbach (3 ítems): {cronbach_alpha:.4f}')
    print(f'  - Correlación con Satisfacción con la Vida: Pearson = {corr_pearson:.4f}, Spearman = {corr_spearman:.4f}')

    print('\n4. Exportando tabla de estadísticos descriptivos ponderados (FEX_C)...')
    w = base_unificada['FEX_C'].values
    desc_rows = []
    for col, nombre in [
        ('satisfaccion_vida', 'Bienestar evaluativo (satisfacción con la vida, 0-10)'),
        ('afecto_puro', 'Bienestar experiencial (índice afectivo 3 ítems, 0-10)'),
        ('ingreso_total_log', 'Logaritmo del ingreso total del hogar'),
        ('satisfaccion_salud', 'Satisfacción con la salud (0-10)'),
        ('satisfaccion_trabajo', 'Satisfacción con la ocupación (0-10)'),
    ]:
        if col in base_unificada.columns:
            vals = pd.to_numeric(base_unificada[col], errors='coerce')
            mask = vals.notna()
            v, wm = vals[mask].values, w[mask]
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
    print(f'\n¡Consolidación y auditoría finalizadas! Descriptivos en: {out_desc}')

if __name__ == '__main__':
    main()
