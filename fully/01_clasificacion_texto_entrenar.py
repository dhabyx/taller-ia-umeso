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

DATOS_EXTRA = [
    # SOPORTE
    ("No me llegan los correos de verificación a mi bandeja de entrada", "soporte"),
    ("La aplicación se queda cargando y nunca termina de abrir", "soporte"),
    ("Tengo problemas para actualizar mis datos de perfil", "soporte"),
    ("El sistema me desconecta a cada rato, incluso mientras lo estoy usando", "soporte"),
    ("No puedo restablecer mi contraseña, el enlace me da error", "soporte"),
    ("Me aparece un mensaje de 'error de servidor' al intentar guardar los cambios", "soporte"),
    ("No puedo subir archivos, se queda al 99% y falla", "soporte"),
    ("La página tarda demasiado en cargar, pareciera que está caída", "soporte"),
    ("No puedo ver el historial de mis operaciones, aparece en blanco", "soporte"),
    ("Me sale un error de permiso denegado cuando intento acceder al panel", "soporte"),

    # VENTAS
    ("Quisiera conocer los planes disponibles para pequeñas empresas", "ventas"),
    ("¿Tienen algún paquete especial para instituciones educativas?", "ventas"),
    ("Me interesa saber el precio si contrato el servicio por un año", "ventas"),
    ("¿Ofrecen algún tipo de prueba gratis antes de contratar?", "ventas"),
    ("Necesito una cotización para 20 usuarios con soporte incluido", "ventas"),
    ("¿Hay alguna promoción si traigo a otro cliente?", "ventas"),
    ("Quisiera comparar el plan básico con el plan premium", "ventas"),
    ("¿Puedo cambiar de plan más adelante sin penalización?", "ventas"),
    ("Estoy evaluando opciones, podrían enviarme una propuesta comercial", "ventas"),
    ("¿Ofrecen integración con otras herramientas en los planes avanzados?", "ventas"),

    # RECLAMO
    ("Me cobraron un monto mayor al que aparece en el contrato", "reclamo"),
    ("Realicé un pago y aún así me bloquearon el acceso al servicio", "reclamo"),
    ("Tengo cargos duplicados en mi tarjeta por el mismo mes", "reclamo"),
    ("Quiero presentar una queja por la mala atención que recibí", "reclamo"),
    ("Llevo varios días esperando una respuesta y nadie me contacta", "reclamo"),
    ("Me prometieron un descuento que nunca aplicaron en la factura", "reclamo"),
    ("Cancelé el servicio y aun así me están cobrando", "reclamo"),
    ("El soporte cerró mi caso sin haber resuelto el problema", "reclamo"),
    ("No estoy de acuerdo con el último ajuste en mi facturación", "reclamo"),
    ("Necesito que revisen el cobro, no corresponde al uso real que hice", "reclamo"),
]

DATOS_TALLER = [
    # --- SOPORTE (Problemas técnicos, acceso, configuración) ---
    ("Olvidé mi contraseña y el link de recuperación no me llega", "soporte"),
    ("La pantalla se queda en blanco después de iniciar sesión", "soporte"),
    ("No puedo subir mi foto de perfil, me da error de formato", "soporte"),
    ("¿Cómo puedo cambiar el correo asociado a mi cuenta?", "soporte"),
    ("La aplicación se cierra sola cuando intento exportar el reporte", "soporte"),
    ("No encuentro la opción para activar el modo oscuro", "soporte"),
    ("Me sale un código de error 503 cada vez que guardo", "soporte"),
    ("El sistema no está sincronizando los datos en mi celular", "soporte"),
    ("Necesito ayuda para configurar la integración con mi calendario", "soporte"),
    ("El audio se corta durante las videollamadas", "soporte"),
    ("No me deja descargar la factura en PDF, el botón no hace nada", "soporte"),
    ("He intentado entrar desde Chrome y Safari y en ambos falla", "soporte"),
    ("¿Tienen algún manual para entender el panel de control?", "soporte"),
    ("Mi cuenta aparece como bloqueada temporalmente", "soporte"),
    ("La velocidad de carga es insoportablemente lenta hoy", "soporte"),
    ("No recibo las notificaciones push en mi teléfono", "soporte"),
    ("Borré un proyecto por error, ¿se puede restaurar?", "soporte"),
    ("El buscador no encuentra clientes que sé que existen", "soporte"),

    # --- VENTAS (Interés de compra, precios, planes, demos) ---
    ("Me gustaría agendar una demostración para mi equipo", "ventas"),
    ("¿Cuál es el costo del plan Enterprise anual?", "ventas"),
    ("Quiero saber si ofrecen descuentos por volumen de usuarios", "ventas"),
    ("Estoy buscando una solución para gestión de inventario, ¿esto me sirve?", "ventas"),
    ("¿Tienen planes especiales para ONGs o fundaciones?", "ventas"),
    ("Necesito una cotización formal para presentar a mi jefe", "ventas"),
    ("¿Cuáles son las diferencias entre el plan Básico y el Pro?", "ventas"),
    ("Me interesa contratar pero quiero pagar con transferencia bancaria", "ventas"),
    ("¿El precio incluye el soporte técnico 24/7 o se paga aparte?", "ventas"),
    ("Vengo recomendado por otro cliente, ¿tienen código de referido?", "ventas"),
    ("Quisiera probar la herramienta antes de comprar la licencia", "ventas"),
    ("¿Hacen factura fiscal para empresas extranjeras?", "ventas"),
    ("Estamos evaluando cambiar de proveedor y queremos ver su propuesta", "ventas"),
    ("¿Tienen algún descuento si contrato por 2 años?", "ventas"),
    ("¿Cuál es el número máximo de usuarios en el plan estándar?", "ventas"),
    ("Me interesa el producto, ¿me puede llamar un asesor?", "ventas"),
    ("¿Ofrecen capacitación inicial si compramos el servicio?", "ventas"),
    ("¿Puedo empezar con el plan mensual y luego pasar al anual?", "ventas"),

    # --- RECLAMO (Quejas, cobros indebidos, bajas, enojo) ---
    ("Me han cobrado dos veces la misma factura este mes", "reclamo"),
    ("Quiero darme de baja inmediatamente, no estoy satisfecho", "reclamo"),
    ("El servicio al cliente es pésimo, nadie me resuelve nada", "reclamo"),
    ("Exijo una devolución de mi dinero, el producto no funciona", "reclamo"),
    ("Llevo tres días esperando respuesta a mi ticket urgente", "reclamo"),
    ("Me prometieron una funcionalidad que no existe, es publicidad engañosa", "reclamo"),
    ("Siguen llegando cargos a mi tarjeta aunque ya cancelé", "reclamo"),
    ("No estoy de acuerdo con el aumento de precio sin aviso", "reclamo"),
    ("La calidad del servicio ha bajado mucho últimamente", "reclamo"),
    ("Es imposible comunicarse con ustedes por teléfono", "reclamo"),
    ("Mi gestor de cuenta nunca está disponible cuando lo necesito", "reclamo"),
    ("Quiero poner una queja formal por el trato recibido", "reclamo"),
    ("El sistema estuvo caído todo el día y perdimos ventas", "reclamo"),
    ("Me cobraron la renovación automática y yo la había desactivado", "reclamo"),
    ("No cumplen con los tiempos de entrega prometidos", "reclamo"),
    ("La factura tiene cargos extra que no reconozco", "reclamo"),
    ("Es muy difícil cancelar la suscripción, ponen muchas trabas", "reclamo"),
    ("Me siento estafado con lo que compré", "reclamo"),
]

DATOS = DATOS + DATOS_EXTRA + DATOS_TALLER

STOPWORDS_ES = [
    # Artículos
    "el", "la", "los", "las",
    "un", "una", "unos", "unas",

    # Conjunciones
    "y", "e", "ni", "o", "u", "pero", "aunque", "sino", "que",

    # Pronombres personales
    "yo", "tú", "tu", "usted", "ustedes",
    "él", "ella", "ellos", "ellas",
    "nosotros", "nosotras", "vosotros", "vosotras",

    # filtro de datos observados
    # "no", "si", "se", "de",
]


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
            # stop_words=STOPWORDS_ES,
            ngram_range=(1, 2),
        )),
        # Clasifica las frases para asignarle una clase (soporte, ventas, reclamo)
        ("clf", LogisticRegression(solver='lbfgs', max_iter=1000)),
    ])

    print("Entrenando modelo de clasificación de texto...")
    pipeline.fit(X_train, y_train)

    # Obtener nombres de los atributos de TF-IDF
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = tfidf.get_feature_names_out()
    mostrar_top_palabras_por_clase(clf, feature_names, top_n=10)

    print("\nEvaluación en conjunto de prueba:")
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))

    # visualizar los errores encontrados
    analizar_errores(X_test, y_test, y_pred)

    # Evaluación Visual
    print("\nGenerando matriz de confusión...")
    ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test)
    plt.title("¿Qué tan bien clasificó el modelo?")
    plt.show()  # Abre una ventana con el gráfico

    # Guardar modelo
    OUTPUT_PATH = "modelo_texto.joblib"
    joblib.dump(pipeline, OUTPUT_PATH)
    print(f"\n✅ Modelo guardado en: {OUTPUT_PATH}")

    # Mini demo
    while True:
        texto = input("\nEscribe un texto para clasificar (o 'salir'): ").strip()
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
