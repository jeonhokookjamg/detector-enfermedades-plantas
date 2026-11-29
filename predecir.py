# -*- coding: utf-8 -*-
"""
Diagnostica UNA foto de hoja con el modelo entrenado.

Uso:  python predecir.py ruta/a/la/foto.jpg

Primero ejecuta detector_plantas.py para entrenar y guardar el modelo.
"""
import os
import sys

import joblib

from detector_plantas import extraer_rasgos

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) < 2:
        print("Uso: python predecir.py ruta/a/la/foto.jpg")
        sys.exit(1)
    ruta = sys.argv[1]
    paquete = joblib.load(os.path.join(BASE, "modelo_guardado.joblib"))
    modelo = paquete["modelo"]

    rasgos = extraer_rasgos(ruta).reshape(1, -1)
    pred = modelo.predict(rasgos)[0]
    print(f"\nFoto: {ruta}")
    print(f"Diagnóstico: {pred}  (modelo: {paquete['nombre']})")

    if hasattr(modelo, "predict_proba"):
        probas = modelo.predict_proba(rasgos)[0]
        orden = probas.argsort()[::-1][:3]
        print("Confianza (top 3):")
        for i in orden:
            print(f"  {modelo.classes_[i]}: {probas[i] * 100:.1f} %")
    print("\nNota: diagnóstico orientativo de un proyecto de aprendizaje;")
    print("no sustituye la revisión de un agrónomo.")


if __name__ == "__main__":
    main()
