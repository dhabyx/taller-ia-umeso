Guía de uso en Google Colab
===========================

Esta carpeta contiene variantes en formato Notebook (.ipynb) para ejecutar los ejemplos del taller directamente en Google Colab.

Requisitos previos
------------------
- Cuenta de Google (para usar Colab y Drive, si deseas guardar modelos).
- Conexión a Internet.
- (Opcional) Clave de API de NVIDIA (`NVIDIA_API_KEY`) para los ejemplos 04 y 05.

Sugerencias generales
---------------------
- Ejecuta las celdas en orden de arriba hacia abajo.
- La primera celda suele instalar dependencias con `pip`. Espera a que termine antes de continuar.
- Para guardar artefactos (modelos, imágenes) de forma persistente, monta Google Drive en la primera celda opcional que aparece en cada notebook.
- En los ejemplos de visión (05) puedes subir una imagen desde tu equipo usando `google.colab.files.upload()`.

Notebooks incluidos
-------------------
0) 00_check_entorno_colab.ipynb — Verifica librerías instaladas y GPU.

1) 01_clasificacion_texto_entrenar.ipynb — Entrena un modelo de texto (TF‑IDF + Regresión Logística) y muestra métricas + matriz de confusión.

2) 02_clasificacion_texto_usar_modelo.ipynb — Carga el modelo entrenado y clasifica textos nuevos.

3) 03_clasificacion_imagenes.ipynb — Clasificación de dígitos (sklearn) con reporte y visualizaciones inline.

4) 04_nvidia_chat_texto.ipynb — Llama a un modelo de chat de NVIDIA. Requiere `NVIDIA_API_KEY`.

5) 05_nvidia_vision_llama.ipynb — Envía una imagen (Base64) a un modelo multimodal de NVIDIA. Requiere `NVIDIA_API_KEY`.

Gestión de NVIDIA_API_KEY
-------------------------
- En Colab no es recomendable fijar claves de API en claro. Usa la celda que pide la clave de forma oculta con `getpass` y la exporta a `os.environ` sólo durante la sesión.

Guardar/cargar modelos en Drive
-------------------------------
- En 01 y 02 hay celdas opcionales para montar Google Drive y definir rutas como `/content/drive/MyDrive/taller-ia/modelo_texto.joblib`.

Problemas comunes
-----------------
- Matplotlib no muestra gráficos: asegúrate de ejecutar la celda con `%matplotlib inline`.
- Falta de librerías: ejecuta la celda de instalación `pip install -q ...` y vuelve a intentar.
- Timeout al llamar la API de NVIDIA: verifica conectividad y que el modelo/endpoint estén disponibles. Reintenta bajando `max_tokens` o `temperature`.
