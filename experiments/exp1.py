import os
import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.LinearRegression import LinearRegression
from utils.metrics import mse, rmse, mae

X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5]
])

y = np.array([
    10,
    15,
    20,
    25
])

model = LinearRegression(
    learning_rate=0.01,
    n_iterations=1000
)

model.fit(X, y)

print("Weights:", model.weights)
print("Bias:", model.bias)

predictions = model.predict(X)

print("Predictions:")
print(predictions)
print("MSE:", mse(y, predictions))
print("RMSE:", rmse(y, predictions))
print("MAE:", mae(y, predictions))


plt.scatter(X[:, 0], y, color='blue', label='Actual')
plt.scatter(X[:, 0], predictions, color='red', label='Predicted')
plt.xlabel('Feature 1')
plt.ylabel('Target')
plt.title('Actual vs Predicted')
plt.legend()
plt.show()
model.plot_loss()
