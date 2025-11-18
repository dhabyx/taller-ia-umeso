#!/usr/bin/env python3
"""
03_clasificacion_imagenes_v2.py
Entrena un modelo para reconocer números (Digits) y muestra:
1. Reporte de métricas detallado.
2. Matriz de confusión visual (Mapa de calor).
"""

import matplotlib.pyplot as plt
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

def main():
    # 1. CARGAR DATOS
    print("Cargando dataset de dígitos...")
    digits = datasets.load_digits()

    # --- MOMENTO DIDÁCTICO 1: Ver la 'Materia Prima' ---
    print(f"Imagen de ejemplo (matriz 8x8) #{digits.target[0]} :\n{digits.images[0]}")
    _, axes = plt.subplots(nrows=1, ncols=4, figsize=(10, 3))
    for ax, image, label in zip(axes, digits.images, digits.target):
        ax.set_axis_off()
        ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")
        ax.set_title(f"Ej: {label}")
    print("(Cierra la ventana de imágenes para continuar...)")
    plt.show()

    # 2. APLANADO (Flattening)
    # Convertimos la matriz 8x8 en una fila de 64 números
    n_samples = len(digits.images)
    data = digits.images.reshape((n_samples, -1))

    # 3. DIVISIÓN (Train / Test)
    X_train, X_test, y_train, y_test = train_test_split(
        data, digits.target, test_size=0.3, shuffle=True, random_state=42
    )

    # 4. ENTRENAMIENTO
    classifier = svm.SVC(gamma=0.001)
    print(f"\nEntrenando modelo con {len(X_train)} imágenes...")
    classifier.fit(X_train, y_train)

    # 5. PREDICCIÓN
    y_pred = classifier.predict(X_test)

    # --- REPORTE DETALLADO ---
    print(f"\n--- 📊 REPORTE DE CLASIFICACIÓN ---")
    # Muestra Precision, Recall y F1 para cada número (0 al 9)
    print(classification_report(y_test, y_pred))

    # --- MATRIZ DE CONFUSIÓN GRÁFICA ---
    print("Generando matriz de confusión visual...")
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        ax=ax,
        cmap='viridis',  # Un mapa de color moderno
        colorbar=True
    )
    ax.set_title("Matriz de Confusión: ¿Qué números confunde la IA?")
    print("👁️  Se abrió la ventana con la matriz de confusión.")
    plt.show()

    # --- MOMENTO DIDÁCTICO 2: Ver predicciones finales ---
    print("\nMostrando ejemplos de predicción...")
    _, axes = plt.subplots(nrows=1, ncols=4, figsize=(10, 3))
    for ax, image, prediction, real in zip(axes, X_test[:4], y_pred[:4], y_test[:4]):
        ax.set_axis_off()
        image = image.reshape(8, 8)
        ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")
        color = 'green' if prediction == real else 'red'
        ax.set_title(f"Pred: {prediction}\nReal: {real}", color=color)
    plt.show()

if __name__ == "__main__":
    main()
