# Detector de enfermedades en plantas por foto

**Autor: José Ángel Maldonado Guzmán**
Ingeniería en Computación · UAEMex Valle de Chalco

**Demo en vivo:** https://jeonhokookjamg.github.io/detector-enfermedades-plantas/ — sube la foto de una hoja y el modelo entrenado la diagnostica directamente en tu navegador, sin servidores.

Un programa de Machine Learning que, dada la **foto de una hoja**, dice de qué planta es y si está sana o qué enfermedad tiene.

## ¿Qué detecta?

9 clases de tres cultivos:

| Planta | Estados que distingue |
|---|---|
| Papa | Sana · Tizón temprano · Tizón tardío |
| Jitomate | Sano · Tizón temprano · Tizón tardío · Moho de la hoja |
| Pimiento | Sano · Mancha bacteriana |

## Resultados

Medidos sobre fotos que el modelo **nunca vio** durante el entrenamiento (25 % de los datos, reservados para la prueba):

| Modelo | Exactitud |
|---|---|
| Random Forest | 88.7 % |
| SVM | 92.3 % |

*(Los números reales de la corrida están en `resultados.txt`.)*

## ¿Cómo funciona?

Sin redes neuronales: Machine Learning clásico, en tres pasos.

1. **La foto se convierte en números.** De cada hoja se extraen rasgos con significado físico: histograma de color HSV, proporción de píxeles verdes / amarillos / cafés (la enfermedad se ve, literalmente, como pérdida de verde), textura (bordes y manchas) y estadísticas por zonas de la imagen.
2. **Dos modelos aprenden** de esos números: un Random Forest y una SVM. Se comparan y se guarda el mejor.
3. **Diagnóstico nuevo:** `predecir.py` aplica el mismo proceso a una foto nueva y entrega el diagnóstico con su nivel de confianza.

## Cómo ejecutarlo

```bash
pip install scikit-learn pillow numpy joblib

# 1. Entrenar y evaluar (genera resultados.txt y modelo_guardado.joblib)
python detector_plantas.py

# 2. Diagnosticar una foto
python predecir.py ruta/a/la/foto.jpg
```

## Datos

Las fotos provienen de **PlantVillage**, un dataset público de investigación con hojas fotografiadas en condiciones controladas. Se usa un subconjunto de 9 clases (máximo 220 fotos por clase). El dataset no se incluye en este repositorio por su tamaño; se descarga de su fuente pública original.

## Limitaciones honestas

- Las fotos de PlantVillage son hojas sobre fondo controlado; una foto tomada en el campo, con tierra y otras plantas detrás, es más difícil. El paso siguiente del proyecto es probar (y luego entrenar) con fotos reales de campo.
- Es un proyecto de aprendizaje: el diagnóstico es orientativo y no sustituye la revisión de un agrónomo.

## Qué aprendí

- A representar imágenes con rasgos diseñados a mano y a entender qué mira el modelo.
- A comparar modelos con una evaluación honesta (datos de prueba nunca vistos).
- Que en imágenes, el color y la textura ya cuentan buena parte de la historia.
