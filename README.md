# Linear Regression From Scratch

This repository implements a simple Linear Regression model from scratch in Python, together with small utility modules for loss functions and evaluation metrics. The goal is educational: to illustrate how gradient descent updates model parameters, compute loss, and evaluate performance.

**Models**

- **`LinearRegression`** (`model/LinearRegression.py`):
  - A baseline linear regression implemented with batch gradient descent.
  - Typical constructor arguments: `learning_rate`, `epochs`, `verbose`.
  - Key methods:
    - `fit(X, y)`: trains the model on feature matrix `X` and target `y`.
    - `predict(X)`: returns predictions for input `X`.
  - Learned attributes: `weights` (coefficient vector) and `bias`.

**Utilities**

- `utils/loss.py`: contains loss functions used for training (e.g., mean squared error).
- `utils/metrics.py`: contains evaluation metrics such as RMSE and R².

**Usage (example)**

```python
from model.LinearRegression import LinearRegression
from utils.metrics import rmse, r2_score

# assume X_train, y_train, X_test, y_test are numpy arrays
model = LinearRegression(learning_rate=0.01, epochs=1000)
model.fit(X_train, y_train)
preds = model.predict(X_test)

print("RMSE:", rmse(y_test, preds))
print("R2:", r2_score(y_test, preds))
```

**Examples & Experiments**

- See `experiments/exp1.py` for a minimal script showing training and evaluation.

**Files**

- `model/LinearRegression.py` — model implementation.
- `utils/loss.py` — loss helpers.
- `utils/metrics.py` — evaluation metrics.
- `experiments/exp1.py` — example experiment script.
# linear-regression-from-scratch
