# logistic_regression_iris.py

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def main():
    # Dataset embebido
    X, y = load_iris(return_X_y=True)

    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # Modelo de Regresión Logística
    clf = LogisticRegression(
        max_iter=200,
        solver="lbfgs",
        random_state=42
    )

    # Entrenamiento
    clf.fit(X_train, y_train)

    # Inferencia
    y_pred = clf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
