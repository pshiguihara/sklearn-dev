from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score

# Dataset embebido
X, y = load_iris(return_X_y=True)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Modelo
clf = DecisionTreeClassifier(random_state=42, max_depth=3)

# Entrenamiento (debería mostrar: "Realizando entrenamiento")
clf.fit(X_train, y_train)

# Inferencia (debería mostrar: "Realizando inferencia")
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

