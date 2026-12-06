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

## 4. Orden de Ejecución para una Corrida Única Reproducible

Coloque los archivos de datos (`base_final_embedings.csv`, `validacion_final.xlsx` y los archivos de embeddings) en el directorio padre del repositorio y ejecute en orden:

```bash
# 1. Auditoría de muestra, índice afectivo de 3 ítems y tabla de estadísticos descriptivos
python 01_procesamiento_datos/01_consolidacion_y_depuracion_ecv2024.py

# 2. Modelos econométricos de referencia (Cuadros 2 y 3, con y sin satisfacciones de dominio)
python 03_modelos_estadisticos_y_ml/01_modelos_estadisticos_referencia.py

# 3. Evaluación predictiva de las 15 especificaciones (Cuadros 4 y 5 + pruebas pareadas Nadeau-Bengio)
python 03_modelos_estadisticos_y_ml/02_evaluacion_group_kfold.py

# 4. Generación de todas las figuras oficiales (Figuras 1 a 7 en PDF vectorial y PNG 300 DPI)
#    La Figura 7 lee directamente los resultados de resultados_group_kfold_y_holdout.xlsx
python 04_visualizacion_y_figuras/generar_figuras.py
```

---

## 5. Notas Metodológicas Clave del Código

* **Escala completa 0–10 en bienestar evaluativo:** Se recuperan las 712 observaciones con respuesta `0` (*nada satisfecho*) en `satisfaccion_vida` para preservar intacta la muestra oficial de $N = 178\,511$ personas en $85\,384$ hogares.
* **Bienestar experiencial unificado:** Todos los scripts (econometría, aprendizaje automático y figuras 1, 3 y 6) construyen exactamente el mismo índice puramente afectivo de tres ítems: $(\text{felicidad\_ayer} + (10 - \text{preocupacion\_ayer}) + (10 - \text{tristeza\_ayer})) / 3$.
* **Pruebas pareadas en validación cruzada:** `02_evaluacion_group_kfold.py` calcula la desviación estándar muestral (`ddof=1`), usa el cuantil exacto de Student ($gl = 9$), reporta valores $p$ reales e incluye la corrección de **Nadeau y Bengio (2003)** para pliegues correlacionados.
* **Sin binarios en Git:** Las imágenes y archivos PDF generados se excluyen mediante `.gitignore` y se producen directamente desde `generar_figuras.py`.
