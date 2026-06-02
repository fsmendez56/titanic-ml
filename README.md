# Titanic ML

Modelo de árbol de decisión para predecir si un pasajero del Titanic sobrevivió o no, usando el dataset clásico de Kaggle.

## Funciones

### `load_data(path)`

Carga el archivo CSV desde la ruta indicada y lo devuelve como un DataFrame de pandas.

### `explore_data(data)`

Muestra un resumen del dataset: cuántas filas y columnas tiene, cuántos valores nulos hay por columna, estadísticas básicas (media, mínimo, máximo) y el porcentaje global de supervivencia.

### `clean_data(data)`

Prepara los datos para el modelo en cuatro pasos:

- Rellena los valores faltantes de `Age` con la mediana y los de `Embarked` con el valor más frecuente.
- Elimina la columna `Cabin` porque tiene más del 77% de valores nulos.
- Convierte `Sex` a números (0 = hombre, 1 = mujer) y `Embarked` a columnas dummy.
- Descarta columnas que no aportan información al modelo: `PassengerId`, `Name` y `Ticket`.

### `select_features(df)`

Elige las 8 variables que se usarán para entrenar (`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked_Q`, `Embarked_S`) y separa el objetivo (`Survived`). También imprime la correlación de cada variable con la supervivencia para ver cuáles pesan más.

### `split_data(X, y)`

Divide los datos en 80% para entrenar y 20% para evaluar, manteniendo la misma proporción de supervivientes en ambos conjuntos (`stratify=y`).

### `train_model(X_train, y_train)`

Entrena un árbol de decisión con los datos de entrenamiento. Los parámetros `max_depth=5` y `min_samples_leaf=10` limitan el tamaño del árbol para evitar que memorice los datos en lugar de aprender patrones generales.

### `evaluate_model(model, X_train, y_train, X_test, y_test)`

Mide qué tan bien predice el modelo comparando sus predicciones con los valores reales. Muestra el accuracy en entrenamiento y en prueba, la diferencia entre ambos (gap) y un reporte con precisión, recall y F1 por clase.

### `interpret_results(model, df)`

Extrae la importancia de cada variable según el árbol entrenado e imprime un ranking con una barra visual. Indica cuál fue la variable más determinante para las predicciones.

### `plot_results(model, df, y_test, y_pred, importances)`

Genera cuatro gráficas y las guarda en `titanic_resultados.png`:

1. **Matriz de confusión**: cuántos aciertos y errores tuvo el modelo.
2. **Importancia de variables**: ranking visual de las 8 features.
3. **Supervivencia por clase y sexo**: quiénes sobrevivieron más según clase y género.
4. **Distribución de edad**: cómo se distribuye la edad entre sobrevivientes y no sobrevivientes.

## Librerías utilizadas

| Librería       | Uso                                                                             |
| -------------- | ------------------------------------------------------------------------------- |
| `pandas`       | Carga y manipulación del dataset                                                |
| `numpy`        | Operaciones numéricas auxiliares                                                |
| `matplotlib`   | Generación de gráficas                                                          |
| `seaborn`      | Estilos visuales para las gráficas                                              |
| `scikit-learn` | División de datos, entrenamiento del árbol de decisión y métricas de evaluación |

## Instalación y ejecución

```bash
git clone <url-del-repo>
cd titanic-ml
uv sync
source .venv/bin/activate
uv run main.py
```
