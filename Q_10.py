
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import pandas as pd
import joblib
# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- Manual Search ----------------
knn1 = KNeighborsClassifier(n_neighbors=3)
knn1.fit(X_train, y_train)
manual_score = knn1.score(X_test, y_test)

# ---------------- Grid Search ----------------
param_grid = {
    "C":[1,10,20],
    "kernel":["linear","rbf"]
}

grid = GridSearchCV(SVC(), param_grid, cv=5)
grid.fit(X_train, y_train)
grid_score = grid.best_score_

# ---------------- Random Search ----------------
random = RandomizedSearchCV(
    SVC(),
    param_grid,
    n_iter=5,
    cv=5,
    random_state=42
)
random.fit(X_train, y_train)
random_score = random.best_score_

# ---------------- Random Forest ----------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_score = rf.score(X_test, y_test)

# ---------------- AdaBoost ----------------
ada = AdaBoostClassifier(n_estimators=100, random_state=42)
ada.fit(X_train, y_train)
ada_score = ada.score(X_test, y_test)

# ---------------- Gradient Boosting ----------------
gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)
gb.fit(X_train, y_train)
gb_score = gb.score(X_test, y_test)

# ---------------- XGBoost ----------------
xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
xgb.fit(X_train, y_train)
xgb_score = xgb.score(X_test, y_test)

# ---------------- Comparison Table ----------------
result = pd.DataFrame({
    "Model":[
        "Manual Search",
        "Grid Search",
        "Random Search",
        "Random Forest",
        "AdaBoost",
        "Gradient Boosting",
        "XGBoost"
    ],
    "Accuracy":[
        manual_score,
        grid_score,
        random_score,
        rf_score,
        ada_score,
        gb_score,
        xgb_score
    ]
})

print(result)

# ---------------- Save Best Model ----------------
joblib.dump(grid.best_estimator_, "best_model.pkl")

print("\nBest Model Saved Successfully")