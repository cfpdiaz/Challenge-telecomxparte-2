# Informe técnico: Análisis de `challenge 3.ipynb`

Este documento explica cómo se obtuvo el resultado del cuaderno y detalla cada paso detectado a partir de las celdas de código y markdown.

## 1) Resumen del cuaderno

- Total de celdas: **37** (código: **16**, markdown: **21**, raw: **0**).
- Estructura detectada:
  - # **Objetivos del Desafío**
  - ## **Preparación de los Datos**
  - # **CARGAR LOS DATOS DESDE ESTA DIRECCION**
  - # **Verificación de la Proporción de Cancelación (Churn)**
  - # **Balanceo de Clases**
  - # **Normalización o Estandarización (si es necesario)**
  - # **Correlación y Selección de Variables**
  - # **Análisis de Correlación**
  - # **Análisis Dirigido**
  - # **Modelado Predictivo**
  - # **Utilizando otro modelo**
  - ## **Redes neuronales**
  - # **Comparar el rendimiento de los modelos: Analizar las métricas de evaluación (Accuracy, Precision, Recall, F1-score, Matriz de Confusión) para determinar cuál modelo tuvo el mejor desempeño en la predicción de la cancelación, considerando el desbalance de clases.**
  - ### **Formular una conclusión estratégica:** Basado en el análisis de datos, la correlación, las tendencias y la importancia de las variables de los modelos, resumir los principales factores que influyen en la cancelación y proponer posibles acciones para retener clientes.
  - ## Conclusión Estratégica: Factores Clave que Influyen en la Cancelación y Acciones de Retención

## 2) Librerías y dependencias

Librerías importadas: sklearn, pandas, pd, matplotlib, seaborn, sns, plt, metrics_df.

## 3) Fuentes de datos

No se detectaron rutas de datos en funciones de carga comunes.

## 4) Metodología paso a paso (por celda)

**Paso 4** — Cargar los datos desde la URL
**Paso 16** — Inicializar el estandarizador
**Paso 21** — Analizar la relación de algunas variables categóricas clave con la cancelación
**Paso 25** — --- Modelo 1: Regresión Logística (Requiere estandarización) ---
**Paso 27** — --- Modelo 3: K-Nearest Neighbors (KNN) (Requiere estandarización) ---
**Paso 29** — --- Modelo 4: Red Neuronal (MLPClassifier) (Requiere estandarización) ---
**Paso 32** — @title Model

_Observación:_ Los pasos se infieren del primer comentario o de la primera instrucción en cada celda.

## 5) Técnicas, visualizaciones y métricas

- Algoritmos/técnicas inferidas: scikit-learn, Random Forest, Regresión logística
- Métricas referenciadas: accuracy_score, confusion_matrix, classification_report
- Celdas con llamadas de graficación: **2**
- Imágenes en salidas: **7**; tablas HTML: **6**

## 6) Salidas relevantes

**Salida 1:**

```
customerID Churn                                           customer  \
0  0002-ORFBO    No  {'gender': 'Female', 'SeniorCitizen': 0, 'Part...   
1  0003-MKNFE    No  {'gender': 'Male', 'SeniorCitizen': 0, 'Partne...   
2  0004-TLHLJ   Yes  {'gender': 'Male', 'SeniorCitizen': 0, 'Partne...   
3  0011-IGKFF   Yes  {'gender': 'Male', 'SeniorCitizen': 1, 'Partne...   
4  0013-EXCHZ   Yes  {'gender': 'Female', 'SeniorCitizen': 1, 'Part...   

                                             phone  \
0   {'PhoneService': 'Yes', 'MultipleLines': 'No'}   
1  {'PhoneService': 'Yes', 'MultipleLines': 'Yes'}   
2   {'PhoneService': 'Yes', 'MultipleLines': 'No'}   
3   {'PhoneService': 'Yes', 'MultipleLines': 'No'}   
4   {'PhoneService': 'Yes', 'MultipleLines': 'No'}   

                                 …
```

**Salida 2:**

```
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 7267 entries, 0 to 7266
Data columns (total 6 columns):
 #   Column      Non-Null Count  Dtype 
---  ------      --------------  ----- 
 0   customerID  7267 non-null   object
 1   Churn       7267 non-null   object
 2   customer    7267 non-null   object
 3   phone       7267 non-null   object
 4   internet    7267 non-null   object
 5   account     7267 non-null   object
dtypes: object(6)
memory usage: 340.8+ KB
```

**Salida 3:**

```
Primeras filas del conjunto de entrenamiento escalado:
```

**Salida 4:**

```
SeniorCitizen    tenure  Charges.Monthly  gender_Male  Partner_Yes  \
0      -0.410137  1.843563         1.385001    -1.148571     1.023570   
1      -0.410137 -0.936480        -1.651969    -1.148571    -0.976972   
2       2.438207  1.553111         1.343399    -1.148571     1.023570   
3      -0.410137  0.100850         0.409080    -1.148571    -0.976972   
4      -0.410137 -0.563041         0.811236    -1.148571     1.023570   

   Dependents_Yes  PhoneService_Yes  MultipleLines_No phone service  \
0        1.596063          0.313712                       -0.334166   
1       -0.626542          0.313712                       -0.334166   
2       -0.626542          0.313712                       -0.334166   
3       -0.626542          0.313712                       -0.334166   
4        …
```

**Salida 5:**

```
Primeras filas del conjunto de prueba escalado:
```

**Salida 6:**

```
SeniorCitizen    tenure  Charges.Monthly  gender_Male  Partner_Yes  \
0      -0.410137 -1.102452        -1.648502     0.870647    -0.976972   
1       2.438207 -0.065123        -1.671036     0.870647    -0.976972   
2      -0.410137 -0.148109         0.884040     0.870647     1.023570   
3      -0.410137 -1.019466        -0.422967    -1.148571    -0.976972   
4      -0.410137  1.179673        -0.513105     0.870647    -0.976972   

   Dependents_Yes  PhoneService_Yes  MultipleLines_No phone service  \
0       -0.626542          0.313712                       -0.334166   
1       -0.626542          0.313712                       -0.334166   
2       -0.626542          0.313712                       -0.334166   
3       -0.626542          0.313712                       -0.334166   
4       -…
```

**Salida 7:**

```
<Figure size 800x600 with 1 Axes>
```

**Salida 8:**

```
<Figure size 800x600 with 1 Axes>
```

**Salida 9:**

```
<Figure size 1000x600 with 1 Axes>
```

**Salida 10:**

```
<Figure size 800x600 with 1 Axes>
```

**Salida 11:**

```
Forma del conjunto de entrenamiento (X_train): (5813, 6559)
Forma del conjunto de prueba (X_test): (1454, 6559)
Forma de las etiquetas de entrenamiento (y_train): (5813,)
Forma de las etiquetas de prueba (y_test): (1454,)
```

**Salida 12:**

```
/usr/local/lib/python3.11/dist-packages/sklearn/utils/validation.py:2739: UserWarning: X does not have valid feature names, but LogisticRegression was fitted with feature names
  warnings.warn(
```

**Salida 13:**

```
--- Evaluación del Modelo de Regresión Logística ---
Accuracy: 0.7634112792297112

Reporte de Clasificación:
              precision    recall  f1-score   support

       False       0.85      0.82      0.84      1080
        True       0.54      0.59      0.56       374

    accuracy                           0.76      1454
   macro avg       0.69      0.71      0.70      1454
weighted avg       0.77      0.76      0.77      1454


Matriz de Confusión:
[[889 191]
 [153 221]]

--- Evaluación del Modelo Random Forest ---
Accuracy: 0.781292984869326

Reporte de Clasificación:
              precision    recall  f1-score   support

       False       0.82      0.91      0.86      1080
        True       0.61      0.40      0.49       374

    accuracy                           0.78      1454
 …
```

**Salida 14:**

```
--- Evaluación del Modelo K-Nearest Neighbors (KNN) ---
Accuracy: 0.7324621733149931

Reporte de Clasificación:
              precision    recall  f1-score   support

       False       0.75      0.96      0.84      1080
        True       0.38      0.06      0.11       374

    accuracy                           0.73      1454
   macro avg       0.56      0.51      0.47      1454
weighted avg       0.65      0.73      0.65      1454


Matriz de Confusión:
[[1042   38]
 [ 351   23]]
```

**Salida 15:**

```
--- Evaluación del Modelo Red Neuronal (MLPClassifier) ---
Accuracy: 0.7297111416781293

Reporte de Clasificación:
              precision    recall  f1-score   support

       False       0.87      0.75      0.81      1080
        True       0.48      0.67      0.56       374

    accuracy                           0.73      1454
   macro avg       0.67      0.71      0.68      1454
weighted avg       0.77      0.73      0.74      1454


Matriz de Confusión:
[[812 268]
 [125 249]]
```

_Se omitieron 17 salidas adicionales._

## 7) Interpretación del flujo de trabajo

No se observan rutas a datasets; el cuaderno podría generar o recibir datos de otra forma. Se aplican **algoritmos** de modelado identificados. El desempeño se **evalúa** con las métricas indicadas. Se incluyen **visualizaciones** para explorar o comunicar resultados.

## 8) Reproducibilidad


1. Abre `challenge 3.ipynb` en Jupyter.
2. Verifica que las librerías importadas estén instaladas.
3. Ajusta las rutas de datos (si las hay) según tu entorno.
4. Ejecuta las celdas en orden (`Restart & Run All`).
5. Revisa las salidas y gráficas generadas.
