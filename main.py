"""Predict diabetes progression and compare regression models on held-out data."""
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
for model in (LinearRegression(), Ridge(alpha=0.1), RandomForestRegressor(random_state=0)):
    pred = model.fit(Xtr, ytr).predict(Xte)
    print(f"{type(model).__name__:24s} MAE {mean_absolute_error(yte, pred):6.2f}  R2 {r2_score(yte, pred):.3f}")
