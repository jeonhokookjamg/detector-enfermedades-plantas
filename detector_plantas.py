# -*- coding: utf-8 -*-
"""
Detector de enfermedades en plantas por foto
=============================================
Proyecto 2 de Machine Learning de José Ángel Maldonado Guzmán.

Idea: dada la FOTO de una hoja, el programa dice de qué planta es y si está
sana o qué enfermedad tiene (entre 9 clases de papa, jitomate y pimiento).

Método (sin redes neuronales, Machine Learning clásico):
  1. Cada foto se convierte en NÚMEROS que describen la hoja:
     - histograma de color HSV (los colores de la hoja y de las manchas),
     - proporción de píxeles verdes / amarillos / cafés (la enfermedad
       se ve, literalmente, como pérdida de verde),
     - textura: qué tan "áspera" es la imagen (bordes y manchas),
     - estadísticas de brillo y saturación por zonas de la imagen.
  2. Con esos números se entrenan DOS modelos y se comparan:
     - Random Forest (bosque de árboles de decisión)
     - SVM (máquina de vectores de soporte)
  3. Se evalúan sobre fotos que el modelo NUNCA vio (conjunto de prueba)
     y se reporta la exactitud real de cada uno.

Datos: PlantVillage (dataset público de investigación, hojas fotografiadas
en condiciones controladas). Subconjunto de 9 clases.

Uso:  python detector_plantas.py
Salida: resultados en pantalla, resultados.txt y modelo_guardado.joblib
"""
import os
import sys
import time
import unicodedata

import numpy as np
from PIL import Image

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(BASE, "datos-repo", "raw", "color")
MAX_POR_CLASE = 220          # fotos por clase (equilibrio entre clases)
IMG = 96                     # tamaño al que se reduce cada foto

# Nombre técnico de la carpeta -> nombre legible para humanos
CLASES = {
    "Potato___Early_blight":        ("Papa", "Tizón temprano"),
    "Potato___Late_blight":         ("Papa", "Tizón tardío"),
    "Potato___healthy":             ("Papa", "Sana"),
    "Tomato___Early_blight":        ("Jitomate", "Tizón temprano"),
    "Tomato___Late_blight":         ("Jitomate", "Tizón tardío"),
    "Tomato___Leaf_Mold":           ("Jitomate", "Moho de la hoja"),
    "Tomato___healthy":             ("Jitomate", "Sana"),
    "Pepper,_bell___Bacterial_spot": ("Pimiento", "Mancha bacteriana"),
    "Pepper,_bell___healthy":       ("Pimiento", "Sano"),
}


def sin_acentos(s):
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


def extraer_rasgos(ruta):
    """Convierte una foto de hoja en un vector de números que la describen."""
    img = Image.open(ruta).convert("RGB").resize((IMG, IMG))
    rgb = np.asarray(img).astype(np.float32) / 255.0
    hsv = np.asarray(img.convert("HSV")).astype(np.float32)
    h, s, v = hsv[..., 0] / 179.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0

    rasgos = []
    # 1) Histograma de tono (color dominante: verde, amarillo, café...)
    hist_h, _ = np.histogram(h, bins=18, range=(0, 1), density=True)
    rasgos.extend(hist_h / (hist_h.sum() + 1e-9))
    # 2) Histograma de saturación
    hist_s, _ = np.histogram(s, bins=8, range=(0, 1), density=True)
    rasgos.extend(hist_s / (hist_s.sum() + 1e-9))
    # 3) Proporciones de colores "de diagnóstico"
    verde = np.mean((h > 0.16) & (h < 0.48) & (s > 0.25))
    amarillo = np.mean((h >= 0.08) & (h <= 0.16) & (s > 0.25))
    cafe = np.mean((h >= 0.03) & (h < 0.08) & (s > 0.15) & (v < 0.75))
    oscuro = np.mean(v < 0.25)
    rasgos.extend([verde, amarillo, cafe, oscuro])
    # 4) Estadísticas globales por canal
    for canal in (rgb[..., 0], rgb[..., 1], rgb[..., 2], s, v):
        rasgos.extend([canal.mean(), canal.std()])
    # 5) Textura: magnitud media del gradiente (manchas y bordes)
    gris = rgb.mean(axis=2)
    gx = np.abs(np.diff(gris, axis=1)).mean()
    gy = np.abs(np.diff(gris, axis=0)).mean()
    rasgos.extend([gx, gy])
    # 6) Lo mismo, pero por tercios de la imagen (dónde está el daño)
    for tercio in np.array_split(h, 3, axis=0):
        rasgos.append(np.mean((tercio > 0.16) & (tercio < 0.48)))
    return np.array(rasgos, dtype=np.float32)


def cargar_datos():
    X, y = [], []
    clases_presentes = []
    for carpeta, (planta, estado) in CLASES.items():
        ruta_clase = os.path.join(DATOS, carpeta)
        if not os.path.isdir(ruta_clase):
            print(f"  (sin datos para {carpeta}, se omite)")
            continue
        archivos = sorted(f for f in os.listdir(ruta_clase)
                          if f.lower().endswith((".jpg", ".jpeg", ".png")))
        archivos = archivos[:MAX_POR_CLASE]
        etiqueta = f"{planta} — {estado}"
        clases_presentes.append(etiqueta)
        for f in archivos:
            try:
                X.append(extraer_rasgos(os.path.join(ruta_clase, f)))
                y.append(etiqueta)
            except Exception:
                pass
        print(f"  {etiqueta}: {len(archivos)} fotos")
    return np.array(X), np.array(y), clases_presentes


def main():
    print("=" * 66)
    print("DETECTOR DE ENFERMEDADES EN PLANTAS POR FOTO")
    print("=" * 66)
    if not os.path.isdir(DATOS):
        print("\nNo se encontró la carpeta de datos:", DATOS)
        print("Descarga primero el dataset PlantVillage (ver README).")
        sys.exit(1)

    print("\nCargando fotos y extrayendo rasgos...")
    t0 = time.time()
    X, y, clases = cargar_datos()
    print(f"\nTotal: {len(X)} fotos · {len(clases)} clases · "
          f"{X.shape[1]} rasgos por foto · {time.time() - t0:.0f} s")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    print(f"Entrenamiento: {len(X_tr)} fotos · Prueba: {len(X_te)} fotos")

    print("\nEntrenando Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    acc_rf = accuracy_score(y_te, rf.predict(X_te))

    print("Entrenando SVM...")
    svm = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
    svm.fit(X_tr, y_tr)
    acc_svm = accuracy_score(y_te, svm.predict(X_te))

    if acc_rf >= acc_svm:
        mejor, nombre_mejor, acc_mejor = rf, "Random Forest", acc_rf
    else:
        mejor, nombre_mejor, acc_mejor = svm, "SVM", acc_svm

    reporte = classification_report(y_te, mejor.predict(X_te),
                                    zero_division=0)
    lineas = [
        "",
        "=" * 66,
        "RESULTADOS (sobre fotos que el modelo nunca vio)",
        "=" * 66,
        f"Random Forest : {acc_rf * 100:.1f} % de exactitud",
        f"SVM           : {acc_svm * 100:.1f} % de exactitud",
        f"Mejor modelo  : {nombre_mejor} ({acc_mejor * 100:.1f} %)",
        "",
        "Detalle por clase del mejor modelo:",
        reporte,
    ]
    print("\n".join(lineas))

    with open(os.path.join(BASE, "resultados.txt"), "w", encoding="utf-8") as f:
        f.write("Detector de enfermedades en plantas por foto\n")
        f.write(f"Fotos: {len(X)} · Clases: {len(clases)} · "
                f"Prueba: {len(X_te)} fotos\n")
        f.write("\n".join(sin_acentos(l) for l in lineas))
    joblib.dump({"modelo": mejor, "nombre": nombre_mejor, "clases": clases},
                os.path.join(BASE, "modelo_guardado.joblib"))
    print("Guardado: resultados.txt y modelo_guardado.joblib")


if __name__ == "__main__":
    main()
