# Modelación del Bienestar Subjetivo en Colombia: Comparación entre Métodos Econométricos, Aprendizaje Automático y Embeddings de Modelos de Lenguaje

**Autor:** Wilson Daniel Gaona Guacaneme  
**Programa:** Maestría en Estadística Aplicada — Universidad Santo Tomás  

Este repositorio contiene el código completo de auditoría de datos, serialización textual, generación de representaciones vectoriales (*embeddings*), estimación econométrica, evaluación predictiva de aprendizaje automático y generación de las 7 figuras oficiales del trabajo de grado.

---

## 1. Fuente Oficial de Microdatos (DANE)

Los datos primarios provienen de la **Encuesta Nacional de Calidad de Vida (ECV) 2024** del Departamento Administrativo Nacional de Estadística (DANE) de Colombia ($N = 178\,511$ personas de 15 años o más en $85\,384$ hogares):

* **Portal de Microdatos del DANE — ECV 2024:** [Catálogo 861](https://microdatos.dane.gov.co/index.php/catalog/861)
* **Módulos integrados:**
  1. Características y composición del hogar
  2. Datos de la vivienda y servicios del hogar
  3. Condiciones de vida del hogar y tenencia de bienes
  4. Salud
  5. Educación
  6. Fuerza de trabajo
  7. Tecnologías de información y comunicación

---

## 2. Estructura del Repositorio

```text
.
├── 01_procesamiento_datos/
│   ├── 01_consolidacion_y_depuracion_ecv2024.py      # Auditoría muestral, recuperación de ceros (0-10), Alfa de Cronbach (3 ítems) y descriptivos
│   └── 02_seleccion_y_depuracion_variables.py        # Filtrado de variables explicativas por completitud y varianza
│
├── 02_generacion_embeddings/
│   ├── 01_preparacion_datos_serializacion.py         # Serialización textual excluyendo dependientes y clásicas; conserva llave (DIRECTORIO, SECUENCIA_P, ORDEN)
│   ├── 02_generar_embeddings_small_api_openai.py     # Embeddings vía API de OpenAI (text-embedding-3-small, d = 1536)
│   └── 03_generar_embeddings_qwen_local.py           # Embeddings locales con Alibaba-NLP/gte-Qwen2-1.5B-instruct (d = 1536, corte 512 tokens)
│
├── 03_modelos_estadisticos_y_ml/
│   ├── 01_modelos_estadisticos_referencia.py         # Logit Ordenado (no ponderado, clúster hogar) y WLS (FEX_C, clúster hogar), con y sin dominios
│   └── 02_evaluacion_group_kfold.py                  # Evaluación 10-Folds GroupKFold + Test Holdout 10 %, pruebas pareadas (Nadeau y Bengio, 2003) y subgrupos
│
├── 04_visualizacion_y_figuras/
│   └── generar_figuras.py                            # Script maestro de Figuras 1 a 7 en PDF vectorial y PNG (300 DPI)
│
├── requirements.txt                                  # Dependencias fijadas (Python 3.13.1)
└── README.md
```

---

## 3. Requisitos e Instalación

Entorno verificado con **Python 3.13.1**:

```bash
pip install -r requirements.txt
```

> **Nota sobre la API de OpenAI (`02_generar_embeddings_small_api_openai.py`):**  
> El script lee la clave desde la variable de entorno `OPENAI_API_KEY` (nunca almacena credenciales en el código):
> ```powershell
> $env:OPENAI_API_KEY="sk-tu-api-key-aqui"
> ```
> El modelo local `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (`03_generar_embeddings_qwen_local.py`) corre localmente en GPU/CPU sin costo de API.

---

## 4. Reproducción Completa desde los Microdatos Crudos del DANE

### 4.1. Insumos necesarios
1. **Microdatos crudos de la ECV 2024 (DANE):** descargue los 7 módulos en formato CSV desde el [Catálogo 861 del DANE](https://microdatos.dane.gov.co/index.php/catalog/861) y colóquelos en la carpeta `./datos/` (o en la carpeta raíz de datos):
   - `Datos de la vivienda.csv`
   - `Condiciones de vida del hogar y tenencia de bienes.csv`
   - `Salud.csv`
   - `Características y composición del hogar.csv`
   - `Educación.csv`
   - `Servicios del hogar.csv`
   - `Fuerza de trabajo.csv`
2. **Diccionario de saltos lógicos (`Diccionario_datos_ENCV2024.xlsx`):** incluido en este repositorio (construido a partir del diccionario oficial del DANE en el Catálogo 861, hoja `ajuste`). El paso 01 lo usa automáticamente para aplicar los saltos lógicos de la encuesta.

### 4.2. Orden de ejecución (carpetas `01` a `04`)

> **Importante sobre `--reconstruir`:** si `base_final_embedings.csv` ya existe y ejecuta `01_consolidacion_y_depuracion_ecv2024.py` **sin** `--reconstruir`, el script solo audita la base existente y genera los descriptivos (no vuelve a consolidar los 7 CSV crudos). Para reconstruir todo desde cero, pase `--reconstruir`.

```bash
# --- 01. Procesamiento de datos ---
# 1a. Consolida los 7 CSV crudos del DANE, aplica saltos lógicos y construye la muestra final
#     Genera: base_final_embedings.csv, validacion_final.xlsx y estadisticos_descriptivos_ecv2024.xlsx
python 01_procesamiento_datos/01_consolidacion_y_depuracion_ecv2024.py --reconstruir

# 1b. (Opcional) Filtrado de completitud (< 80 % nulos) y varianza sobre validacion_final.xlsx
#     Genera: base_para_embeddings_filtrada_final.csv
python 01_procesamiento_datos/02_seleccion_y_depuracion_variables.py

# --- 02. Generación de embeddings ---
# 2a. Serialización textual (excluye dependientes, identificadores y bloque clásico)
#     Genera: base_textos_serializados.csv y variables_serializacion.csv
python 02_generacion_embeddings/01_preparacion_datos_serializacion.py

# 2b. Embeddings OpenAI (requiere OPENAI_API_KEY en el entorno; proceso de varias horas)
#     Genera: "embeding generados con text-embedding-3-small.csv"
python 02_generacion_embeddings/02_generar_embeddings_small_api_openai.py

# 2c. Embeddings locales Qwen (requiere GPU CUDA recomendada; proceso de varias horas)
#     Genera: "embeding generados con qwen.csv" y embeddings_qwen.pkl
python 02_generacion_embeddings/03_generar_embeddings_qwen_local.py

# --- 03. Modelos estadísticos y de aprendizaje automático ---
# 3a. Logit Ordenado y WLS ponderado con y sin dominios (tarda horas;
#     use --solo-descriptivos para exportar únicamente descriptivos_continuas.csv,
#     descriptivos_categoricas.csv y descriptivos_departamento.csv)
#     Genera: resultados_modelos_tradicionales_completos.xlsx
python 03_modelos_estadisticos_y_ml/01_modelos_estadisticos_referencia.py

# 3b. Evaluación 10-Folds GroupKFold + Test Holdout 10 % de las 15 especificaciones (tarda horas)
#     Genera: resultados_group_kfold_y_holdout.xlsx
python 03_modelos_estadisticos_y_ml/02_evaluacion_group_kfold.py

# --- 04. Visualización y figuras ---
# 4. Genera las 7 figuras oficiales en PDF vectorial y PNG (300 DPI)
#    Genera: imagenes_tesis_final/ (Figuras 1 a 7)
python 04_visualizacion_y_figuras/generar_figuras.py
```

---

## 5. Notas Metodológicas Clave del Código

* **Escala completa 0–10 en bienestar evaluativo:** Se recuperan las 712 observaciones con respuesta `0` (*nada satisfecho*) en `satisfaccion_vida` para preservar intacta la muestra oficial de $N = 178\,511$ personas en $85\,384$ hogares.
* **Bienestar experiencial unificado:** Todos los scripts (econometría, aprendizaje automático y figuras 1, 3 y 6) construyen exactamente el mismo índice puramente afectivo de tres ítems: $(\text{felicidad\_ayer} + (10 - \text{preocupacion\_ayer}) + (10 - \text{tristeza\_ayer})) / 3$.
* **Pruebas pareadas en validación cruzada:** `02_evaluacion_group_kfold.py` calcula la desviación estándar muestral (`ddof=1`), usa el cuantil exacto de Student ($gl = 9$), reporta valores $p$ reales e incluye la corrección de **Nadeau y Bengio (2003)** para pliegues correlacionados.
* **Sin binarios en Git:** Las imágenes y archivos PDF generados se excluyen mediante `.gitignore` y se producen directamente desde `generar_figuras.py`.
