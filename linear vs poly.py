import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, validation_curve

#  1. Load Data 
housing = fetch_california_housing()
X = housing.data[:300, [0]]  # Using MedInc
y = housing.target[:300]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#  2. Visualization of Fits 
degrees = [1, 3, 15]
plt.figure(figsize=(18, 5))

# We use X.min and X.max to ensure the curve covers the entire data spread and smooth X_range
X_range = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)

for i, degree in enumerate(degrees):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree)),
        ("linear", LinearRegression())
    ])
    model.fit(X_train, y_train)
    y_pred_range = model.predict(X_range)
    
    plt.subplot(1, 3, i + 1)
    plt.scatter(X_train, y_train, color='blue', alpha=0.4, label='Training Data')
    plt.scatter(X_test, y_test, color='green', alpha=0.4, label='Test Data')
    plt.plot(X_range, y_pred_range, color='red', lw=2, label='Smooth Fit')
    
    title = f"Degree {degree}"
    plt.title(title)
    plt.xlabel("Median Income")
    plt.ylabel("House Value")
    plt.ylim(0, 6)
    plt.legend()

plt.tight_layout()
plt.show()

#  3. Validation Curve (Error vs. Model Complexity) 
degree_range = np.arange(1, 21)
train_scores_vc, test_scores_vc = validation_curve(
    Pipeline([("scaler", StandardScaler()), ("poly", PolynomialFeatures()), ("linear", LinearRegression())]),
    X, y, param_name="poly__degree", param_range=degree_range,
    scoring="neg_mean_squared_error", cv=5
)

plt.figure(figsize=(10, 5))
plt.plot(degree_range, -np.mean(train_scores_vc, axis=1), 'o-', label="Training Error", color='blue')
plt.plot(degree_range, -np.mean(test_scores_vc, axis=1), 'o-', label="Validation Error", color='red')
plt.xlabel("Polynomial Degree (Complexity)")
plt.ylabel("MSE")
plt.title("Validation Curve: Bias-Variance Tradeoff")
plt.yscale('log')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

