#Question-1

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Try different values of n_neighbors
neighbors = [3, 5, 7, 11, 13, 15]

best_score = 0
best_k = 0

for k in neighbors:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)
    print("n_neighbors =", k, "Accuracy =", score)

    if score > best_score:
        best_score = score
        best_k = k

# Best result
print("\nBest n_neighbors =", best_k)
print("Highest Accuracy =", best_score)


#Question-2

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Hyperparameter values
C_values = [1, 10, 20]
kernels = ["linear", "rbf"]

best_score = 0
best_C = 0
best_kernel = ""

# Manual Hyperparameter Tuning
for c in C_values:
    for k in kernels:
        model = SVC(C=c, kernel=k)
        model.fit(X_train, y_train)

        score = model.score(X_test, y_test)
        print("C =", c, "Kernel =", k, "Accuracy =", score)

        if score > best_score:
            best_score = score
            best_C = c
            best_kernel = k

# Best Hyperparameters
print("\nBest C =", best_C)
print("Best Kernel =", best_kernel)
print("Highest Accuracy =", best_score)


#Question-3

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
import pandas as pd

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Create SVM model
model = SVC()

# Parameter grid
param_grid = {
    "C": [1, 10, 20],
    "kernel": ["linear", "rbf"]
}

# Grid Search CV
grid = GridSearchCV(model, param_grid, cv=5)
grid.fit(X_train, y_train)

# Create DataFrame
results = pd.DataFrame(grid.cv_results_)

# Display important columns
print(results[["param_C", "param_kernel", "mean_test_score"]])

# Best parameters and score
print("\nBest Parameters:", grid.best_params_)
print("Best Score:", grid.best_score_)


#Question-4
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.svm import SVC
import pandas as pd

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Create SVM model
model = SVC()

# Parameter grid
param_grid = {
    "C": [1, 10, 20],
    "kernel": ["linear", "rbf"]
}

# Randomized Search CV
random = RandomizedSearchCV(
    model,
    param_distributions=param_grid,
    n_iter=5,
    cv=5,
    random_state=42
)

# Train model
random.fit(X_train, y_train)

# Create DataFrame
results = pd.DataFrame(random.cv_results_)

# Display important columns
print(results[["param_C", "param_kernel", "mean_test_score"]])

# Best parameters and score
print("\nBest Parameters:", random.best_params_)
print("Best Score:", random.best_score_)

# Compare with Grid Search
print("\nComparison with Grid Search:")
print("Grid Search checks all combinations.")
print("Randomized Search checks only 5 random combinations.")
print("Grid Search may give the best result but takes more time.")
print("Randomized Search is faster and often gives similar results.")



#Question-5

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)



#Question-6

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# AdaBoost Model
ada = AdaBoostClassifier(n_estimators=100, random_state=42)
ada.fit(X_train, y_train)
ada_pred = ada.predict(X_test)
print("AdaBoost Accuracy:", accuracy_score(y_test, ada_pred))

# Gradient Boosting Model
gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
print("Gradient Boosting Accuracy:", accuracy_score(y_test, gb_pred))


#Question-7

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create XGBoost model
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))


#Question-8

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest model
model = RandomForestClassifier(random_state=42)

# Parameter grid
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [3, 5, 7]
}

# Grid Search
grid = GridSearchCV(model, param_grid, cv=5)
grid.fit(X_train, y_train)

# Best parameters and score
print("Best Parameters:", grid.best_params_)
print("Best Score:", grid.best_score_)


#Question-9

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "SVM": SVC(C=10, kernel="linear"),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
}

# Accuracy list
result = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    result.append([name, acc])

# Comparison Table
print("========== Model Comparison Table ==========\n")

df = pd.DataFrame(result, columns=["Model", "Accuracy"])
print(df)

# Best Model
best = df.loc[df["Accuracy"].idxmax()]
print("\nBest Model:", best["Model"])
print("Best Accuracy:", best["Accuracy"])


