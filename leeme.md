# UIII Act 9: Aprendizaje Semisupervisado y Autosupervisado en Machine Learning
**Alumno:** Arath Valenzuela  
**Número de Control:** 0148  

## Descripción del Problema
En la detección de fraude bancario, auditar millones de transacciones manualmente es inviable. Generalmente solo se cuenta con un pequeño porcentaje de movimientos confirmados (etiquetados) y una gran mayoría sin revisar. Mediante **Aprendizaje Semisupervisado (`SelfTrainingClassifier`)**, el modelo aprovecha los pocos datos conocidos para auto-etiquetar iterativamente aquellos movimientos sin etiqueta en los que supera un umbral de confianza del 85%.

---

## Pasos de Implementación

### 1. Estructura del Proyecto y Entorno Virtual
Se configuró un entorno virtual aislado (`.venv-0148`) con las librerías necesarias (`numpy`, `pandas`, `matplotlib`, `seaborn` y `scikit-learn`) registradas en `requirements.txt`.

### 2. Generación del Conjunto de Datos (`datos/transacciones.csv`)
Se simularon **100 transacciones** con dos variables clave (`Monto_USD` y `Hora_Dia`):
* **80 transacciones legítimas:** Montos promedio de $150 USD en horario diurno (08:00 a 21:00 hrs).
* **20 transacciones fraudulentas:** Montos altos alrededor de $1,800 USD ocurridos en la madrugada (00:00 a 06:00 hrs).
* Se ocultó el **90%** de las etiquetas asignándoles el valor `-1`, dejando únicamente **10 registros auditados** (5 normales y 5 fraudes).

### 3. Escalado de Características
Se aplicó `StandardScaler()` sobre `Monto_USD` y `Hora_Dia` para normalizar las escalas numéricas antes de entrenar el clasificador.

### 4. Entrenamiento Semisupervisado (`SelfTrainingClassifier`)
Se utilizó un `RandomForestClassifier` (100 árboles) como estimador base dentro de `SelfTrainingClassifier(threshold=0.85)`. En cada iteración, el modelo predijo las probabilidades de los datos `-1` e incorporó al conjunto de entrenamiento aquellas predicciones con seguridad $\ge 85\%$.

### 5. Resultados en Consola
Tras finalizar las iteraciones de auto-entrenamiento, el modelo propagó las etiquetas a toda la base de datos:
![Resultados en la terminal](datos/image.png)


### 6. Visualización Comparativa (Gráficas)
En la siguiente captura se observa la comparativa completa: a la izquierda los datos iniciales con el 90% sin etiquetar (gris) y a la derecha el resultado final tras propagar las etiquetas (legítimas en azul y fraudes detectados en rojo):
![Resultados Aprendizaje Semisupervisado](datos/resultado_semisupervisado.png)

### 7. Estructura del proyecto 
![alt text](image.png)