#!/usr/bin/env python3
"""
06_nvidia_vision_json_standard.py
---------------------------------
Envía una imagen local a la IA usando el formato estándar de mensajes multimodales (JSON).
Este es el formato profesional compatible con OpenAI y la mayoría de las APIs modernas.

Requisitos:
  - Imagen 'imagen_prueba.jpg' en la misma carpeta.
  - Variable de entorno NVIDIA_API_KEY configurada.
"""

import os
import base64
import requests

# Configuración Global
INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL_NAME = "meta/llama-3.2-11b-vision-instruct"
NOMBRE_IMAGEN = "imagen_prueba.jpg"

def obtener_ruta_imagen(nombre_archivo: str) -> str:
    """Obtiene la ruta absoluta de la imagen vecina al script."""
    directorio_actual = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(directorio_actual, nombre_archivo)

def codificar_imagen_base64(ruta_imagen: str) -> str:
    """Convierte la imagen binaria a texto Base64."""
    with open(ruta_imagen, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def main():
    print(f"--- Iniciando análisis (Formato Estándar JSON) ---")

    # 1. Verificaciones previas
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print("ERROR: Falta la variable de entorno NVIDIA_API_KEY.")
        return

    ruta_completa = obtener_ruta_imagen(NOMBRE_IMAGEN)
    if not os.path.exists(ruta_completa):
        print(f"ERROR: No se encuentra '{NOMBRE_IMAGEN}' junto al script.")
        return

    try:
        print(f"1. Procesando imagen: {NOMBRE_IMAGEN}...")
        imagen_b64 = codificar_imagen_base64(ruta_completa)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json"
        }

        # Prompt del usuario
        instruccion_usuario = (
            "Describe esta imagen detalladamente en español. "
            "Menciona los colores predominantes y la acción principal."
        )

        # --- CAMBIO: DEFINICIÓN DE PERSONALIDAD (PERSONA) ---
        # Aquí es donde ocurre la magia del Prompt Engineering.
        prompt_sarcastico = (
            "Actúa como un crítico de arte moderno extremadamente sarcástico, "
            "esnob y difícil de impresionar. "
            "Mira esta imagen y descríbela con un tono de burla sutil y humor seco. "
            "Señala lo 'básico' o 'cliché' que es la composición. "
            "Hazlo divertido pero mordaz."
        )

        # --- CAMBIO PRINCIPAL AQUÍ ---
        # En lugar de un solo string, enviamos una lista de contenidos.
        # Esto separa limpiamente las instrucciones de los datos visuales.
        contenido_mensaje = [
            {
                "type": "text",
                "text": instruccion_usuario
                # "text": prompt_sarcastico
            },
            {
                "type": "image_url",
                "image_url": {
                    # Nota: Especificamos el prefijo data:image/jpeg (o png)
                    "url": f"data:image/jpeg;base64,{imagen_b64}"
                }
            }
        ]

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": contenido_mensaje
                }
            ],
            "max_tokens": 512,
            "temperature": 0.7
        }

        print("2. Enviando estructura JSON a NVIDIA...")
        resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()

        data = resp.json()
        respuesta_ia = data["choices"][0]["message"]["content"]

        print("\n=== ANÁLISIS DE LA IA ===")
        print(respuesta_ia)
        print("=========================\n")

    except Exception as e:
        print(f"\nOcurrió un error: {e}")

if __name__ == "__main__":
    main()
