Taller de IA — Ejemplos prácticos (texto, imágenes y APIs de NVIDIA)

Este repositorio contiene scripts en Python para un taller de Inteligencia Artificial orientado a:
- Clasificación de texto (entrenar y usar un modelo propio)
- Clasificación de imágenes con Scikit-learn (digits)
- Consumo de modelos de chat y visión de NVIDIA vía API HTTP

Requisitos
-----------
- Python 3.9+ (recomendado 3.10 o 3.11)
- Pip reciente
- (Opcional) GPU con CUDA para PyTorch (no obligatorio)

Instalación rápida
------------------
```
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# Windows: .venv\\Scripts\\activate

pip install -U pip
pip install -r requirements.txt
```

Comprobar entorno
-----------------
```
python 00_check_entorno.py
```

Estructura principal
--------------------
- 00_check_entorno.py — Verifica versiones y librerías
- 01_clasificacion_texto_entrenar.py — Entrena un modelo de texto (TF-IDF + Regresión Logística) y guarda `modelo_texto.joblib`
- 02_clasificacion_texto_usar_modelo.py — Carga `modelo_texto.joblib` y clasifica textos por consola
- 03_clasificacion_imagenes.py — Clasificación de dígitos con sklearn (reporte + matriz de confusión)
- 04_nvidia_chat_texto.py — Llamada a modelo de chat NVIDIA (texto → texto)
- 05_nvidia_vision_llama.py — Análisis de imagen con modelo multimodal de NVIDIA
- fully/ — Versiones completas/alternativas y recursos (incluye `imagen_prueba.jpg` y modelos)
- collab/ — Notebooks listos para Google Colab (variantes de 00–05)
- requirements.txt — Dependencias
- imagen_prueba.jpg — Imagen de ejemplo (también en `fully/`)

Cómo ejecutar
-------------
0) Verificar entorno
```
python 00_check_entorno.py
```

1) Entrenar modelo de texto
```
python 01_clasificacion_texto_entrenar.py
```
Genera `modelo_texto.joblib` y muestra métricas/visualización.

2) Usar el modelo de texto
```
python 02_clasificacion_texto_usar_modelo.py
```
Escribe textos y verás la clase y probabilidades (teclea `salir` para terminar).

3) Clasificación de imágenes (digits)
```
python 03_clasificacion_imagenes.py
```
Entrena un SVM sobre `sklearn.datasets.load_digits()` y muestra ejemplos.

4) Chat con modelos de NVIDIA (texto)
Requiere definir la variable de entorno `NVIDIA_API_KEY`.
```
# Linux/Mac
export NVIDIA_API_KEY="tu_api_key"
# Windows PowerShell
$env:NVIDIA_API_KEY="tu_api_key"

python 04_nvidia_chat_texto.py "Explica en 3 líneas qué es un modelo de lenguaje"
```

5) Visión con modelos de NVIDIA (imagen)
Requisitos: `NVIDIA_API_KEY` y que `imagen_prueba.jpg` esté junto al script.
```
python 05_nvidia_vision_llama.py
```
Envía la imagen en Base64 usando el formato estándar de mensajes multimodales.

Variables de entorno
--------------------
- NVIDIA_API_KEY — Clave de la API de NVIDIA (obligatoria para 04 y 05)

FAQ
---
- ¿Necesito GPU? No es obligatorio para estos ejemplos.
- Matplotlib no abre ventanas: si estás en remoto, usa un backend no interactivo o ejecuta localmente con entorno gráfico.
- `NVIDIA_API_KEY no está definido`: exporta la variable en la misma terminal antes de ejecutar.
- Falta `modelo_texto.joblib`: ejecuta primero `01_clasificacion_texto_entrenar.py` (también hay uno en `fully/`).

Uso en Google Colab
-------------------
En la carpeta `collab/` encontrarás notebooks (`.ipynb`) para abrir directamente en Google Colab. Cada notebook incluye:
- Celda de instalación de dependencias (`pip`).
- Opcional: Montaje de Google Drive para guardar/leer artefactos.
- Para los ejemplos de NVIDIA, una celda que solicita de forma segura tu `NVIDIA_API_KEY`.

Licencia
--------
Este proyecto se distribuye bajo la licencia MIT. Consulta el archivo `LICENSE` para más detalles.

Créditos
--------
Elaborado para talleres de IA UMES Xela 2025. Última actualización: 2025-11-18.
