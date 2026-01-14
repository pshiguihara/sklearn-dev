# random_forest_iris.py
# Ejemplo con el mismo dataset embebido (Iris) usado antes para Decision Trees,
# pero ahora con RandomForestClassifier.

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


def main():
    # Dataset embebido
    X, y = load_iris(return_X_y=True)

    # Split (mismo esquema que antes)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Modelo Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    # Entrenamiento (si editaste BaseForest.fit, debería imprimir "Realizando entrenamiento")
    rf.fit(X_train, y_train)

    # Inferencia (si editaste ForestClassifier.predict, debería imprimir "Realizando inferencia")
    y_pred = rf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
