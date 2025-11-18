#!/usr/bin/env python3
"""
02_clasificacion_texto_usar_modelo.py
Carga el modelo entrenado de texto (modelo_texto.joblib) y clasifica entradas nuevas.
"""

import joblib
import os

MODEL_PATH = "modelo_texto.joblib"

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"⚠ No encontré '{MODEL_PATH}'. Ejecuta primero 01_clasificacion_texto_entrenar.py")
        return

    pipeline = joblib.load(MODEL_PATH)
    print("✅ Modelo cargado correctamente.")
    print("Escribe textos para clasificar (usa 'salir' para terminar).")

    while True:
        texto = input("\nTexto: ").strip()
        if texto.lower() == "salir":
            break
        pred = pipeline.predict([texto])[0]
        proba = pipeline.predict_proba([texto])[0]
        labels = pipeline.classes_
        print(f"→ Predicción: {pred}")
        print("   Probabilidades:")
        for lbl, p in sorted(zip(labels, proba), key=lambda x: -x[1]):
            print(f"   - {lbl}: {p*100:.1f}%")

if __name__ == "__main__":
    main()
