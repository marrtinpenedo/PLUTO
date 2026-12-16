# PLUTO — Explainable AI for Industrial Quality Control

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge) ![SHAP](https://img.shields.io/badge/SHAP-5B4B8A?style=for-the-badge) ![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-111111?style=for-the-badge&logo=ollama&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

[English version](README.md)

PLUTO es un prototipo académico que clasifica piezas industriales como **OK / NOK** a partir de variables de proceso
y explica cada predicción. Combina un autoencoder variacional (VAE) con un clasificador CatBoost, valores SHAP nativos
de CatBoost y un LLM local opcional servido con Ollama, todo tras una interfaz Gradio.

Se desarrolló en el Grado en Inteligencia Artificial de la Universidad de Santiago de Compostela (USC) como proyecto
universitario para un caso de uso de CTAG. PLUTO sigue siendo un prototipo académico. La demo sintética funciona
de forma independiente del dataset y de los modelos industriales.

## 1. Descripción del proyecto

| Pregunta | Respuesta |
|---|---|
| Tarea | Clasificación binaria de piezas (OK / NOK) a partir de variables de proceso |
| Datos | Tabla industrial anonimizada, ~10 000 piezas, 100 variables de entrada, desbalanceada hacia NOK (≈76 % NOK en el hold-out) |
| Modelo | Características del VAE (error de reconstrucción + 12 dimensiones latentes) + CatBoost con categóricas nativas |
| Explicaciones | SHAP nativo de CatBoost, agregado y mostrado en una tabla |
| Asistente | LLM local opcional (Ollama) que redacta en lenguaje natural la predicción y la tabla SHAP |
| Interfaz | Gradio, en `127.0.0.1`, sin enlace público |

## 2. Tecnologías

Python · PyTorch (VAE) · CatBoost (clasificador y SHAP) · pandas · scikit-learn · Gradio · Ollama (opcional).

## 3. Vista previa de la aplicación

Las siguientes capturas muestran la aplicación industrial original con los datos anonimizados autorizados para el proyecto.
Son distintas de la demo sintética opcional descrita más abajo.

### Predicción industrial · NOK

![Aplicación industrial original de PLUTO con una predicción NOK y contribuciones SHAP de CatBoost](docs/assets/industrial-nok.webp)

### Predicción por lotes

![Aplicación industrial original de PLUTO mostrando predicciones por lotes](docs/assets/industrial-batch.webp)

Al seleccionar una fila del lote se abre el detalle de esa pieza concreta. PLUTO calcula y muestra sus contribuciones
SHAP; el asistente puede responder preguntas sobre esa misma pieza y su predicción.

### Pieza seleccionada · detalle de predicción y SHAP

![Vista de detalle de una pieza industrial seleccionada, con su predicción y contribuciones SHAP](docs/assets/industrial-batch-detail.webp)

### Asistente · interpretación de la pieza seleccionada

![Asistente de PLUTO interpretando la predicción y las contribuciones SHAP de una pieza industrial](docs/assets/industrial-assistant.png)

[Vídeo de la aplicación original, con procesamiento por lotes y asistente](doc/AVP3/Dise%C3%B1o%20sin%20t%C3%ADtulo.mp4) · [Vídeo de la demo sintética reproducible](docs/assets/demo-walkthrough.webm)

La demo sintética sigue disponible como alternativa independiente. Genera un modelo pequeño con datos ficticios y no
utiliza el modelo industrial ni evalúa su rendimiento: [ejemplo NOK sintético](docs/assets/demo-nok.png) ·
[ejemplo OK sintético](docs/assets/demo-ok.png).

## 4. Arquitectura

```mermaid
flowchart LR
    Input["Variables de proceso<br/>CSV · Excel · formulario"] --> Validate["Gradio<br/>validación y valores por defecto"]
    Validate --> Numeric["Preprocesamiento numérico<br/>imputar y estandarizar"]
    Validate --> Category["Preprocesamiento categórico<br/>imputar y convertir a texto"]
    Numeric --> VAE["VAE<br/>medias latentes + error de reconstrucción"]
    Numeric --> Features["Entradas de CatBoost<br/>originales + características VAE"]
    Category --> Features
    VAE --> Features
    Features --> Model["CatBoost<br/>P(NOK)"]
    Model --> Decision["Decisión por umbral<br/>NOK si P(NOK) ≥ umbral"]
    Model --> SHAP["SHAP nativo de CatBoost<br/>contribuciones de variables"]
    Decision --> Result["Gradio<br/>predicción + tabla SHAP"]
    SHAP --> Result
    Result --> Context["Contexto del LLM<br/>predicción · umbral · SHAP"]
    Question["Gradio<br/>pregunta del usuario"] --> Context
    Context --> Ollama["Ollama local<br/>interpretación opcional"]
    Ollama --> Answer["Gradio<br/>respuesta en lenguaje natural"]
```

| Módulo | Función |
|---|---|
| [`app/ui.py`](app/ui.py) | Interfaz Gradio: formulario, carga de ficheros, predicción por lotes, asistente |
| [`utils/ml_engine.py`](utils/ml_engine.py) | Pipeline de características (imputación, escalado, VAE) y predicción |
| [`utils/explainer.py`](utils/explainer.py) | SHAP de CatBoost, agregación y selección de las contribuciones principales |
| [`utils/llm_client.py`](utils/llm_client.py) | Construcción del prompt y cliente en streaming para un servidor Ollama local |
| [`utils/demo.py`](utils/demo.py) | Generador de datos ficticios y modelo de demo pequeño y reproducible |
| [`scripts/export_exp05_model.py`](scripts/export_exp05_model.py) | Entrenamiento/exportación del experimento seleccionado (requiere el dataset autorizado) |
| [`data/raw/`](data/raw/) | Dataset original anonimizado de CTAG autorizado para su inclusión pública |
| [`research/`](research) | Los once experimentos, notebooks y resultados históricos |

## 5. Resultados experimentales

Se compararon once enfoques sobre la misma partición estratificada 80/20 (valores históricos en
[`research/evaluation/experiment_results.json`](research/evaluation/experiment_results.json)). **Se seleccionó Exp_05,
VAE + CatBoost, por tener el mayor Recall de la clase OK**, el criterio priorizado en el proyecto.

![Comparación de los once experimentos](docs/assets/experiment_comparison.png)

| Métrica (Exp_05, histórica) | Valor |
|---|---:|
| F1 weighted | 0.67 |
| F1 macro | 0.57 |
| F1 OK | 0.36 |
| F1 NOK | 0.77 |
| Recall OK | 0.39 |
| Recall NOK | 0.76 |

Son resultados modestos y conviene leerlos así:

- La clase OK es la minoritaria, por lo que sus métricas son las más difíciles. Exp_05 cede recall NOK a cambio de recall OK;
  modelos con mayor F1 weighted (p. ej. Exp_06, 0.71) no se eligieron porque su Recall OK es menor.
- El F1 macro de los once experimentos se mantiene entre 0.51 y 0.58 con enfoques muy distintos. Una hipótesis coherente
  con ello es que las variables disponibles aportan información limitada sobre el objetivo; el repositorio no contiene
  el análisis que lo confirmaría y nada de esto atribuye responsabilidad al proveedor de los datos.
- El hold-out tiene 1 999 piezas y no se calcularon intervalos de confianza.

> **Aviso de versiones.** Las cifras históricas de Exp_05 son coherentes con el pipeline *v2* de
> `scripts/export_exp05_model.py` (categóricas nativas, pesos de clase balanceados, umbral elegido por F1 macro
> out-of-fold). Al reejecutar ese script en un entorno nuevo se obtuvo Recall OK 0.36, F1 OK 0.35, F1 macro 0.57 y
> ROC-AUC 0.62: cercano, pero no idéntico. El script antiguo `research/models/experiment_05_ultimate_vae_fe.py` es otro
> pipeline (v1) y da Recall OK 0.28. Detalles en [`docs/portfolio/verification.md`](docs/portfolio/verification.md).

## 6. Explicabilidad e integración con el LLM

PLUTO mantiene separadas cuatro cosas:

1. **Predicción del clasificador**: P(NOK) y la decisión OK/NOK (NOK si P(NOK) alcanza el umbral del modelo).
2. **Contribuciones de las características**: valores SHAP de CatBoost. Describen cómo el *modelo* llegó a su puntuación:
   positivo empuja hacia NOK, negativo hacia OK. El error de reconstrucción y las dimensiones latentes del VAE son
   características calculadas, no sensores.
3. **Interpretación en lenguaje natural**: un LLM local opcional recibe la predicción, el umbral que usa realmente el
   clasificador y la tabla SHAP seleccionada, y los reformula. Puede equivocarse y no tiene acceso al proceso.
4. **Causalidad física de los defectos**: *no* puede determinarse con estas herramientas. SHAP no es causal y el asistente
   es un generador de texto, no un agente autónomo ni un sistema de análisis de causa raíz.

Ollama es opcional (`--ollama-model <modelo instalado>`), solo habla con `127.0.0.1:11434`, rechaza modelos alojados en
la nube y, si falta el servidor o el modelo, muestra un mensaje sencillo.

## 7. Puesta en marcha

Requisitos: Python 3.11 (única versión probada; 3.10–3.12 son el objetivo declarado). PyTorch es la dependencia más grande.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-app.txt                    # PyTorch CPU: añade --extra-index-url https://download.pytorch.org/whl/cpu
```

### Ejecutar el modelo industrial original

El repositorio incluye el artefacto autorizado Exp_05 v2 y los datos anonimizados del proyecto. Este comando arranca la
aplicación original sin volver a entrenar. La app escucha en `127.0.0.1` y no crea un enlace público de Gradio.

```bash
python main.py --model models/exp05_vae_catboost_v2.pkl
```

En `http://127.0.0.1:7860/?__theme=dark`, prueba estos ejemplos de entrada derivados de los datasets anonimizados autorizados:

- [Una pieza OK de v2](data/prueba/pieza_ok.csv) y [una pieza NOK de v2](data/prueba/pieza_nok.csv).
- [Lote de cinco piezas de v1](data/prueba/lote_5_piezas.csv), con predicciones de ambas clases.
- Se conserva sin cambios el archivo preexistente [`data_basic_10k.csv`](data/prueba/data_basic_10k.csv).

Para procesar un lote, selecciona una fila del resultado y pulsa **Ver Detalle de Pieza**. En el panel individual aparecen
su predicción y sus contribuciones SHAP; allí puedes preguntar al asistente por esa pieza seleccionada. Los nuevos CSV
conservan los valores de origen sin escalarlos y excluyen la variable objetivo y las columnas que no usa el modelo. Son
demostraciones funcionales, no un conjunto de evaluación independiente. Consulta la procedencia y la selección de filas
en [`data/prueba/README.md`](data/prueba/README.md). También puedes usar otros CSV o Excel con columnas reconocidas por el
modelo; se ignoran las adicionales y las entradas que falten reciben valores por defecto.

Para activar el asistente local, usa dos terminales. Ollama sirve el modelo en loopback; PLUTO le envía el contexto de la
predicción actual y sus contribuciones SHAP. `qwen2.5:3b` es un ejemplo probado. La primera descarga requiere conexión;
la inferencia se ejecuta localmente.

**Terminal 1 — servidor Ollama**

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

**Terminal 2 — instala el modelo si hace falta y arranca PLUTO**

```bash
ollama list
ollama pull qwen2.5:3b                              # solo si aún no está instalado
python main.py --model models/exp05_vae_catboost_v2.pkl --ollama-model qwen2.5:3b
```

### Alternativa sintética

La demo entrena en unos segundos un modelo muy pequeño con datos ficticios y permite cargar un ejemplo OK o NOK e inspeccionar
la predicción y la tabla SHAP. Para probar su asistente opcional:

```bash
ollama pull <modelo>                                   # el que elijas
python main.py --demo --ollama-model <modelo>
```

Otras opciones:

```bash
python -m utils.demo ./demo-inputs                     # CSV ficticios para los paneles de carga / lotes
pip install pytest && pytest                           # pruebas (aprox. un minuto)
```

`--model` carga un fichero joblib, que puede ejecutar código arbitrario: usa solo artefactos generados por ti o de una
fuente de confianza. La demo sintética entrena su propio modelo al arrancar. Entrenar el pipeline histórico requiere el
dataset autorizado (`python scripts/export_exp05_model.py --data <fichero> --output <pkl>`, dependencias en
`requirements-train.txt`). `requirements.txt` recoge el conjunto más amplio de los experimentos de investigación.

## 8. Limitaciones y privacidad de los datos

- Prototipo académico; no se validó en producción y las métricas anteriores son modestas.
- CTAG autorizó la inclusión pública del dataset original anonimizado en [`data/raw/`](data/raw/), los resultados
  derivados, los modelos entrenados y la documentación técnica. Los autores también aprobaron la publicación en sus portfolios.
  [Informe de privacidad, licencias y permisos (en inglés)](docs/portfolio/privacy-and-permissions.md)
- La aplicación escucha en `127.0.0.1`, usa `share=False`, desactiva la analítica de Gradio y la telemetría de Hugging Face y
  no carga fuentes remotas. Una prueba comprueba que arrancar la app y predecir no abre conexiones no locales.
- Las etiquetas sintéticas siguen una regla inventada: la demo muestra cómo funciona el pipeline, no que detecte defectos.
- Ni SHAP ni el texto del LLM deben usarse para decidir acciones correctivas físicas.

Trabajo futuro (no realizado): intervalos de confianza y particiones repetidas, probabilidades calibradas, una ficha del dataset
y la recogida de variables de proceso adicionales para su evaluación.

## 9. Autores y agradecimientos

Desarrollado por el equipo CTG GT14.

- **Santiago Pereira Olmeda** · [GitHub](https://github.com/santipereeira)
- **Martín Rodríguez Penedo** · [GitHub](https://github.com/marrtinpenedo)
- **Lucas Andrea Martínez Calveiro** · [GitHub](https://github.com/lucasmtnz23)

Grado en Inteligencia Artificial, Universidad de Santiago de Compostela (USC), PIIA 2025/2026. Gracias a CTAG por proponer el
caso de uso. La elección de una licencia del proyecto queda como decisión del equipo.
