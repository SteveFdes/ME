
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import validation_curve, train_test_split

#  1. Load Data 
housing = fetch_california_housing()
X = housing.data[:250, [0]]  # Feature 0: Median Income
y = housing.target[:250]     # Target: House Value

# Split into Training and Test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# dense array of inputs to generate a clean, unsmoothed step prediction line
X_range = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)

#  2. Compare Shallow vs. Deep Tree Fits 
depths = [2, 5, 20]
plt.figure(figsize=(18, 5))

for i, depth in enumerate(depths):
    model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict over continuous range to show step blocks clearly
    y_pred_range = model.predict(X_range)
    
    plt.subplot(1, 3, i + 1)
    plt.scatter(X_train, y_train, color='blue', alpha=0.4, label='Train Data')
    plt.scatter(X_test, y_test, color='green', alpha=0.4, label='Test Data')
    plt.plot(X_range, y_pred_range, color='red', lw=2.5, label='Tree Prediction')
    
    title = f"Depth {depth}"
    plt.title(title, fontsize=12)
    plt.xlabel("Median Income")
    plt.ylabel("House Value")
    plt.ylim(0, 6)
    plt.legend()

plt.suptitle("Decision Tree Depth: Visualizing Bias vs. Variance", fontsize=16, weight='bold')
plt.tight_layout()
plt.show()

#  3. Validation Curve for Tree Depth 
depth_range = np.arange(1, 21)
train_scores, test_scores = validation_curve(
    DecisionTreeRegressor(random_state=42), 
    X, y, param_name="max_depth", param_range=depth_range,
    scoring="neg_mean_squared_error", cv=5
)

# Convert negative MSE from validation_curve back to positive values
train_mse = -np.mean(train_scores, axis=1)
test_mse = -np.mean(test_scores, axis=1)

plt.figure(figsize=(10, 6))
plt.plot(depth_range, train_mse, 'o-', label="Training Error", color='blue')
plt.plot(depth_range, test_mse, 'o-', label="Validation Error", color='red')
plt.xlabel("Max Tree Depth (Complexity)")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("Decision Tree Validation Curve", fontsize=14, weight='bold')
plt.xticks(depth_range)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()