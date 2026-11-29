import numpy as np

# Input data
X = np.array([
    [1, 1],
    [1, 2],
    [1, 3],
    [1, 4]
])

# Actual output values
y = np.array([3, 5, 7, 9])

# Calculate OLS weights
X_transpose = X.T

theta = np.dot(
    np.linalg.pinv(np.dot(X_transpose, X)),
    np.dot(X_transpose, y)
)

print("OLS weights:")
print(theta)