# svc_iris.py
# Ejemplo de clasificación usando SVM (SVC)
# con el dataset embebido Iris.

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


def main():
    # Dataset embebido
    X, y = load_iris(return_X_y=True)

    # Train / Test split (mismo esquema usado antes)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # Modelo SVM (kernel RBF por defecto)
    clf = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=42
    )

    # Entrenamiento
    # (si editaste BaseLibSVM.fit → imprime "Realizando entrenamiento")
    clf.fit(X_train, y_train)

    # Inferencia
    # (si editaste BaseLibSVM.predict → imprime "Realizando inferencia")
    y_pred = clf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
