# insurance_mlflow.py

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv(r"C:\Users\vishn\OneDrive\Desktop\medical_insurance_cleaned.csv")   # replace with your dataset path

# One-hot encode categorical features
df = pd.get_dummies(df, drop_first=True)

# Split features and target
X = df.drop("charges", axis=1)
y = df["charges"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 2. Define models
# -----------------------------
models = {
    "LinearRegression": LinearRegression(),
    "RidgeRegression": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost": XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        n_jobs=-1,
    ),
    "PolynomialRegression": make_pipeline(PolynomialFeatures(degree=2), LinearRegression()),
}

# -----------------------------
# 3. Helper function
# -----------------------------
def evaluate_and_log(model, X_train, X_test, y_train, y_test, model_name):
    with mlflow.start_run(run_name=model_name):
        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # Log metrics
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("MSE", mse)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # Log model
        mlflow.sklearn.log_model(model, model_name)

        print(f"{model_name} → MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.2f}")

        return {"model": model, "rmse": rmse, "r2": r2, "run_id": mlflow.active_run().info.run_id}


# -----------------------------
# 4. Train and log all models
# -----------------------------
results = []
for name, model in models.items():
    res = evaluate_and_log(model, X_train, X_test, y_train, y_test, name)
    res["name"] = name
    results.append(res)

# -----------------------------
# 5. Select best model (lowest RMSE)
# -----------------------------
best_model = min(results, key=lambda x: x["rmse"])
print("\nBest Model:")
print(f"{best_model['name']} → RMSE={best_model['rmse']:.2f}, R2={best_model['r2']:.2f}")
print(f"Run ID: {best_model['run_id']}")
