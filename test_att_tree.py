from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from att_tree import DecisionTreeAttRegressor

data = fetch_california_housing()
X, y = data.data, data.target


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


regressor = DecisionTreeAttRegressor(
    max_depth=4, min_samples_leaf=10, random_state=42
)
regressor.fit(X_train, y_train)


y_pred = regressor.predict(X_test)
print(f"MSE: {mean_squared_error(y_test, y_pred):.4f}")
print(f"R2 score: {r2_score(y_test, y_pred):.4f}")
