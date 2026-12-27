from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import numpy as np

def classification():
    data = load_wine()
    X, y = data.data, data.target
    Xdev, Xtest, ydev, ytest = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM": make_pipeline(StandardScaler(), SVC())
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name, model in models.items():
        scores[name] = cross_val_score(model, Xdev, ydev, cv=cv, scoring="accuracy").mean()
        print(f"{name}: CV accuracy = {scores[name]:.4f}")
    best = max(scores, key=scores.get)
    model = models[best].fit(Xdev, ydev)
    pred = model.predict(Xtest)
    print(f"Selected: {best}; held-out accuracy = {accuracy_score(ytest, pred):.4f}")
    print(classification_report(ytest, pred, target_names=data.target_names, zero_division=0))

def regression():
    # Fictional study hours and score; nonlinear relation with small fixed noise.
    X = np.arange(1, 17, dtype=float).reshape(-1, 1)
    y = 30 + 2*X[:, 0] + 0.18*X[:, 0]**2 + np.array([1,-1,2,0,-2,1,0,2,-1,1,-2,0,1,-1,2,-1])
    Xdev, Xtest, ydev, ytest = train_test_split(X, y, test_size=0.25, random_state=42)
    models = {
        "Dummy": DummyRegressor(strategy="mean"),
        "Linear": LinearRegression(),
        "Polynomial degree 2": make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
    }
    # Same development folds for each model; test set reserved for final evaluation.
    from sklearn.model_selection import KFold
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    scores = {}
    for name, model in models.items():
        scores[name] = -cross_val_score(model, Xdev, ydev, cv=cv, scoring="neg_mean_squared_error").mean()
        print(f"{name}: CV MSE = {scores[name]:.4f}")
    best = min(scores, key=scores.get)
    model = models[best].fit(Xdev, ydev)
    pred = model.predict(Xtest)
    print(f"Selected: {best}; held-out MSE = {mean_squared_error(ytest, pred):.4f}, R2 = {r2_score(ytest, pred):.4f}")
    print("Actual vs predicted:", list(zip(ytest.round(2), pred.round(2))))

if __name__ == "__main__":
    print("CLASSIFICATION")
    classification()
    print("REGRESSION")
    regression()
