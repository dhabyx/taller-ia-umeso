#!/usr/bin/env python3
"""
01_clasificacion_texto_entrenar.py
Entrena un clasificador de texto sencillo (TF-IDF + Regresión Logística)
y guarda el modelo en disco.
"""

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import joblib

# Pequeño dataset de ejemplo (puedes adaptarlo a tu dominio: soporte, ventas, etc.)
DATOS = [
    ("No puedo entrar a la plataforma, mi contraseña no funciona", "soporte"),
    ("La app se cierra cuando abro el mapa", "soporte"),
    ("Quiero saber si tienen descuentos para estudiantes", "ventas"),
    ("¿Puedo pagar el servicio con tarjeta de crédito?", "ventas"),
    ("El sistema está muy lento hoy, casi no responde", "soporte"),
    ("Necesito información para contratar el servicio empresarial", "ventas"),
    ("El cobro de este mes no coincide con lo que uso", "reclamo"),
    ("No reconocen el pago que hice ayer", "reclamo"),
    ("Estoy interesado en una demo del producto", "ventas"),
    ("Se borraron mis datos y necesito recuperarlos", "soporte"),
    ("Quiero cancelar el servicio de forma definitiva", "reclamo"),
]

DATOS = DATOS


def analizar_errores(textos_prueba, etiquetas_reales, etiquetas_predichas):
    """
    Muestra los textos donde el modelo se equivocó.
    Ideal para entender la 'confusión' semántica.
    """
    print("\n--- 🔍 ANÁLISIS DE ERRORES ---")
    errores_encontrados = 0

    # 'zip' nos permite recorrer las tres listas al mismo tiempo
    for texto, real, prediccion in zip(textos_prueba, etiquetas_reales, etiquetas_predichas):

        if real != prediccion:
            errores_encontrados += 1
            print(f"\n❌ Error #{errores_encontrados}")
            print(f"   Texto:      \"{texto}\"")
            print(f"   Era:        {real.upper()}")
            print(f"   El modelo dijo: {prediccion.upper()}")

    if errores_encontrados == 0:
        print("¡Increíble! No hubo errores en el conjunto de prueba.")
    else:
        print(f"\nTotal de errores: {errores_encontrados} de {len(textos_prueba)} casos.")


def mostrar_top_palabras_por_clase(clf, feature_names, top_n=10):
    classes = clf.classes_
    coef = clf.coef_
    for idx, clase in enumerate(classes):
        print(f"\nClase: {clase}")
        # índices ordenados por peso descendente
        top_idx = coef[idx].argsort()[::-1][:top_n]
        for j in top_idx:
            print(f"  {feature_names[j]:30s}  peso: {coef[idx][j]:.4f}")

def main():
    textos = [t for t, _ in DATOS]
    etiquetas = [y for _, y in DATOS]

    X_train, X_test, y_train, y_test = train_test_split(
        textos, etiquetas, test_size=0.3, random_state=42, stratify=etiquetas
    )

    pipeline = Pipeline([
        # Convierte los textos a tokens (palabras)
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
        )),
        # Clasifica las frases para asignarle una clase (soporte, ventas, reclamo)
        ("clf", LogisticRegression(solver='lbfgs', max_iter=1000)),
    ])

    print("Entrenando modelo de clasificación de texto...")
    pipeline.fit(X_train, y_train)

    print("\nEvaluación en conjunto de prueba:")
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Evaluación Visual
    print("\nGenerando matriz de confusión...")
    ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test)
    plt.title("¿Qué tan bien clasificó el modelo?")
    plt.show()  # Abre una ventana con el gráfico

    # Guardar modelo
    OUTPUT_PATH = "modelo_texto.joblib"
    joblib.dump(pipeline, OUTPUT_PATH)
    print(f"\n✅ Modelo guardado en: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
