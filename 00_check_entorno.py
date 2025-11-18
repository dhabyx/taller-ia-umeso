#!/usr/bin/env python3
"""
00_check_entorno.py
Verifica que el entorno tenga las librerías necesarias para el taller.
"""

import sys
import importlib

LIBRERIAS = [
    "requests",
    "numpy",
    "scikit_learn",
    "joblib",
    "torch",
    "torchvision",
    "PIL",
]

ALIASES = {
    "scikit_learn": "sklearn",
    "PIL": "PIL",
}

def check_lib(nombre):
    modname = ALIASES.get(nombre, nombre)
    try:
        mod = importlib.import_module(modname)
        version = getattr(mod, "__version__", "desconocida")
        print(f"[OK] {nombre} instalado (módulo: {modname}, versión: {version})")
        return True
    except ImportError:
        print(f"[FALTA] {nombre} (módulo: {modname}) – instala con:")
        if nombre == "scikit_learn":
            print("   pip install scikit-learn")
        elif nombre == "PIL":
            print("   pip install pillow")
        else:
            print(f"   pip install {nombre}")
        return False

def main():
    print("=== Verificando entorno de Python ===")
    print(f"Python: {sys.version.split()[0]}")
    print()

    ok = True
    for lib in LIBRERIAS:
        if not check_lib(lib):
            ok = False

    # Checar GPU (opcional)
    try:
        import torch
        if torch.cuda.is_available():
            print("\n[INFO] GPU CUDA disponible ✔")
        else:
            print("\n[INFO] GPU CUDA NO disponible (CPU está bien para el taller)")

    except ImportError:
        print("\n[INFO] torch no instalado, omito verificación de GPU.")

    print("\nResumen:")
    if ok:
        print("✅ Entorno listo para el taller.")
    else:
        print("⚠ Aún faltan librerías. Instala lo indicado arriba y vuelve a ejecutar.")

if __name__ == "__main__":
    main()
