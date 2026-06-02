# Paso 1: Importación de librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

FEATURES = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked_Q",
    "Embarked_S",
]
TARGET = "Survived"


# Paso 2: Carga del dataset
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


# Paso 3: Exploración de datos
def explore_data(data: pd.DataFrame) -> None:
    print(f"\nDimensiones: {data.shape[0]} filas x {data.shape[1]} columnas\n")
    print(data.head())

    print("\nTipos de datos y valores nulos\n")
    info_df = pd.DataFrame(
        {
            "Tipo": data.dtypes,
            "Nulos": data.isnull().sum(),
            "% Nulos": (data.isnull().sum() / len(data) * 100).round(2),
            "Únicos": data.nunique(),
        }
    )
    print(info_df)

    print("\nEstadísticas descriptivas\n")
    print(data.describe())

    print("\nTasa de supervivencia global\n")
    survival_rate = data["Survived"].value_counts(normalize=True) * 100
    print(survival_rate.rename({0: "No sobrevivió (%)", 1: "Sobrevivió (%)"}).round(2))


# Paso 4: Limpieza de datos
def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    age_median = df["Age"].median()
    df["Age"] = df["Age"].fillna(age_median)
    print(
        f"\n• Age — {data['Age'].isnull().sum()} nulos imputados con mediana ({age_median})"
    )

    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    print(f"• Embarked — nulos imputados con moda ('{embarked_mode}')")

    df.drop(columns=["Cabin"], inplace=True)
    print("• Cabin — columna eliminada (77% nulos)")

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)
    print("• Sex → 0/1  |  Embarked → dummy variables")

    df.drop(columns=["PassengerId", "Name", "Ticket"], inplace=True)
    print("• PassengerId, Name, Ticket — eliminadas (no informativas)")

    print(f"\nDataset limpio: {df.shape[0]} filas × {df.shape[1]} columnas")
    print(f"Nulos restantes: {df.isnull().sum().sum()}")

    return df


# Paso 5: Selección de variables
def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[FEATURES]
    y = df[TARGET]

    print(f"\nVariables seleccionadas ({len(FEATURES)}): {FEATURES}")
    print(f"Variable objetivo: {TARGET}")

    corr = (
        df[FEATURES + [TARGET]]
        .corr()[TARGET]
        .drop(TARGET)
        .sort_values(key=abs, ascending=False)
    )
    print("\nCorrelación con Survived (|r|)")
    print(corr.round(3).to_string())

    return X, y


# Paso 6: División de datos
def split_data(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nEntrenamiento : {X_train.shape[0]} muestras")
    print(f"Prueba        : {X_test.shape[0]} muestras")
    print(f"Proporción    : 80 / 20")
    return X_train, X_test, y_train, y_test


# Paso 7: Entrenamiento del modelo
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42)
    model.fit(X_train, y_train)
    print(f"\nModelo entrenado — profundidad máxima: {model.get_depth()}")
    return model


# Paso 8: Evaluación del modelo
def evaluate_model(model, X_train, y_train, X_test, y_test) -> np.ndarray:
    y_pred = model.predict(X_test)

    acc_train = accuracy_score(y_train, model.predict(X_train))
    acc_test = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy (entrenamiento) : {acc_train:.4f}")
    print(f"Accuracy (prueba)        : {acc_test:.4f}")
    gap = acc_train - acc_test
    print(
        f"Diferencia (gap)         : {gap:.4f}  {'-> posible sobreajuste' if gap > 0.05 else '✅ OK'}"
    )

    print("\nReporte de clasificación\n")
    print(
        classification_report(
            y_test, y_pred, target_names=["No sobrevivió", "Sobrevivió"]
        )
    )

    return y_pred


# Paso 9: Interpretación de resultados
def interpret_results(model, df: pd.DataFrame) -> pd.Series:
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(
        ascending=False
    )
    print("\nImportancia de variables (feature importance)\n")
    for feat, imp in importances.items():
        bar = "█" * int(imp * 40)
        print(f"{feat:<15} {imp:.4f}  {bar}")
    print(
        f"\n→ La variable más influyente es '{importances.idxmax()}' con {importances.max():.2%} de importancia."
    )
    return importances


# Visualizaciones
def plot_results(model, df: pd.DataFrame, y_test, y_pred, importances) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Análisis del modelo — Titanic", fontsize=15, fontweight="bold")

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["No sobrevivió", "Sobrevivió"]).plot(
        ax=axes[0, 0], colorbar=False, cmap="Blues"
    )
    axes[0, 0].set_title("Matriz de Confusión")

    importances.plot(kind="barh", ax=axes[0, 1], color="steelblue")
    axes[0, 1].set_title("Importancia de Variables")
    axes[0, 1].set_xlabel("Importancia")
    axes[0, 1].invert_yaxis()

    survival_pivot = df.groupby(["Pclass", "Sex"])["Survived"].mean().unstack()
    survival_pivot.rename(columns={0: "Hombre", 1: "Mujer"}).plot(
        kind="bar", ax=axes[1, 0], color=["#4878d0", "#ee854a"]
    )
    axes[1, 0].set_title("Tasa de Supervivencia por Clase y Sexo")
    axes[1, 0].set_ylabel("Tasa de supervivencia")
    axes[1, 0].set_xlabel("Clase")
    axes[1, 0].tick_params(axis="x", rotation=0)
    axes[1, 0].legend(title="Sexo")

    for survived, label, color in [
        (0, "No sobrevivió", "#d62728"),
        (1, "Sobrevivió", "#2ca02c"),
    ]:
        df[df["Survived"] == survived]["Age"].plot(
            kind="hist", bins=20, alpha=0.6, ax=axes[1, 1], label=label, color=color
        )
    axes[1, 1].set_title("Distribución de Edad por Supervivencia")
    axes[1, 1].set_xlabel("Edad")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nGráficas guardadas en 'results.png'")


def main():
    data = load_data("data/titanic.csv")
    explore_data(data)

    df = clean_data(data)
    X, y = select_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    y_pred = evaluate_model(model, X_train, y_train, X_test, y_test)
    importances = interpret_results(model, df)

    plot_results(model, df, y_test, y_pred, importances)


if __name__ == "__main__":
    main()
