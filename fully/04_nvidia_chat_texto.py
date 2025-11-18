#!/usr/bin/env python3
"""
04_nvidia_chat_texto.py
Ejemplo mínimo de llamada a un modelo de chat de NVIDIA (texto → texto).

Uso:
  python 04_nvidia_chat_texto.py "Explica en 3 líneas qué es un modelo de lenguaje"
"""

import os
import sys
import requests
import json

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nvidia-nemotron-nano-9b-v2"  # puedes cambiarlo por otro disponible


def llamar_modelo(prompt: str, model: str = DEFAULT_MODEL) -> str:
    # usando variables de entorno
    api_key = os.environ.get("NVIDIA_API_KEY")
    # usando api_key directamente
    # api_key = "akdJ4ns..."
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY no está definido en las variables de entorno.")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }


    payload = {
        "model": model,
        "messages": [
            # {"role": "system", "content": "Eres un experto sarcástico."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.9,
        "top_p": 1.0,
        "max_tokens": 512,
        "stream": False,
        # "seed": 1234,
        # "stop": ["Luke"],
        # rangos de -2.0 a 2.0
        # "frequency_penalty": 0.0,
        # "presence_penalty": 0.0,

    }
    resp = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        return json.dumps(data, indent=2, ensure_ascii=False)

def main():
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
    else:
        prompt = input("Escribe tu prompt para el modelo de NVIDIA: ")

    try:
        respuesta = llamar_modelo(prompt)
        print("\n=== Respuesta del modelo ===\n")
        print(respuesta)
    except Exception as e:
        print(f"Error llamando al modelo: {e}")

if __name__ == "__main__":
    main()
