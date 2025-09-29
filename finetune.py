import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import warnings
warnings.filterwarnings('ignore')

# Load California housing dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale for SVR
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
lr = LinearRegression()
dtr = DecisionTreeRegressor(random_state=42)
rfr = RandomForestRegressor(random_state=42)
svr = SVR()

# Define parameter grids
lr_params = {
    "fit_intercept": [True, False],
    "positive": [True, False]
}

dtr_params = {
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "criterion": ["squared_error", "friedman_mse"]
}

rfr_params = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["auto", "sqrt"]
}

svr_params = {
    "C": [0.1, 1, 10, 100],
    "epsilon": [0.01, 0.1, 0.2],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto"]
}

# Run hyperparameter tuning
cv = 5
lr_grid = GridSearchCV(lr, lr_params, cv=cv, scoring='neg_root_mean_squared_error')
dtr_random = RandomizedSearchCV(dtr, dtr_params, cv=cv, scoring='neg_root_mean_squared_error', n_iter=10, random_state=42)
rfr_grid = GridSearchCV(rfr, rfr_params, cv=cv, scoring='neg_root_mean_squared_error')
svr_random = RandomizedSearchCV(svr, svr_params, cv=cv, scoring='neg_root_mean_squared_error', n_iter=10, random_state=42)

# Fit models
lr_grid.fit(X_train, y_train)
dtr_random.fit(X_train, y_train)
rfr_grid.fit(X_train, y_train)
svr_random.fit(X_train_scaled, y_train)

# Store best models
models = {
    "Linear Regression": lr_grid.best_estimator_,
    "Decision Tree": dtr_random.best_estimator_,
    "Random Forest": rfr_grid.best_estimator_,
    "SVR": svr_random.best_estimator_
}

# Evaluate
results = {}
for name, model in models.items():
    if name == "SVR":
        preds = model.predict(X_test_scaled)
    else:
        preds = model.predict(X_test)
    results[name] = {
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        "MAE": mean_absolute_error(y_test, preds),
        "R2": r2_score(y_test, preds)
    }

results_df = pd.DataFrame(results).T.sort_values("RMSE")
print("\nPerformance Comparison:\n")
print(results_df)

# Show best hyperparameters
print("\nBest Hyperparameters:")
print("Linear Regression:", lr_grid.best_params_)
print("Decision Tree:", dtr_random.best_params_)
print("Random Forest:", rfr_grid.best_params_)
print("SVR:", svr_random.best_params_)

# Plotting results
plt.figure(figsize=(10, 6))
sns.barplot(x=results_df.index, y=results_df["RMSE"])
plt.title("RMSE of Fine-Tuned Models")
plt.ylabel("RMSE")
plt.xlabel("Model")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
