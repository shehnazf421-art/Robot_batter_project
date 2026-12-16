
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
data = pd.read_csv("battery_data.csv")

# Input features
X = data[
    ["Voltage", "Current", "Motor_Load",
     "Robot_Speed", "Temperature", "Elapsed_Time"]
]

# Target output
y = data["Remaining_Battery_Life"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model 1: Simple Linear Regression
simple_model = LinearRegression()
simple_model.fit(X_train[["Voltage"]], y_train)

simple_prediction = simple_model.predict(X_test[["Voltage"]])

# Model 2: Multiple Linear Regression
multiple_model = LinearRegression()
multiple_model.fit(X_train, y_train)

multiple_prediction = multiple_model.predict(X_test)

# Model 3: Polynomial Regression
poly_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)

poly_model.fit(X_train, y_train)
poly_prediction = poly_model.predict(X_test)

# Compare models
models = {
    "Simple Linear Regression": (simple_model, simple_prediction),
    "Multiple Linear Regression": (multiple_model, multiple_prediction),
    "Polynomial Regression": (poly_model, poly_prediction)
}

best_model = None
best_score = -float("inf")
best_name = ""

print("\nMODEL PERFORMANCE REPORT")

for name, (model, prediction) in models.items():

    r2 = r2_score(y_test, prediction)
    mse = mean_squared_error(y_test, prediction)

    print("\nModel:", name)
    print("R2 Score:", round(r2, 4))
    print("MSE:", round(mse, 4))

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name

# Save best model
joblib.dump(best_model, "best_model.pkl")

print("\nBEST MODEL:", best_name)
print("Best R2 Score:", round(best_score, 4))
print("Model saved successfully!")
