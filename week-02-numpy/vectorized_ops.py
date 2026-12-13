
import numpy as np
import timeit


# ============================================================
# STUDENT DETAILS
# ============================================================

STUDENT_USN = "01FE25BAR047"


# ============================================================
# TASK 1: EUCLIDEAN DISTANCE
# Compare Python loops with NumPy vectorization
# ============================================================

def euclidean_distance_loop(a, b):
    """
    Calculate Euclidean distance using a Python loop.
    This acts as the baseline for performance comparison.
    """
    total = 0

    for x, y in zip(a, b):
        total += (x - y) ** 2

    return total ** 0.5


def euclidean_distance_vectorized(a, b):
    """
    Calculate Euclidean distance using NumPy vectorization.
    No explicit Python loops are used.
    """
    a = np.asarray(a)
    b = np.asarray(b)

    if a.shape != b.shape:
        raise ValueError("Both arrays must have the same shape.")

    return np.linalg.norm(a - b)


# ============================================================
# TASK 2: PAIRWISE DISTANCE MATRIX
# Calculate distances between every pair of data points
# ============================================================

def pairwise_distance_matrix(X):
    """
    Calculate the Euclidean distance between all pairs of rows.

    Input:
        X -> Array of shape (N, D)

    Output:
        Distance matrix of shape (N, N)
    """
    X = np.asarray(X)

    if X.ndim != 2:
        raise ValueError("Input must be a 2D array.")

    # Broadcasting calculates all pairwise differences at once.
    differences = X[:, np.newaxis, :] - X[np.newaxis, :, :]

    # Calculate Euclidean distance along the feature axis.
    distance_matrix = np.linalg.norm(differences, axis=2)

    return distance_matrix


# ============================================================
# TASK 3: ORDINARY LEAST SQUARES (OLS)
# Calculate regression weights using the pseudoinverse
# ============================================================

def fit_ols(X, y):
    """
    Calculate Ordinary Least Squares regression weights.

    Formula:
        theta = pinv(X.T @ X) @ X.T @ y
    """
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("X must be 2D and y must be 1D.")

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples.")

    # Transpose the feature matrix.
    X_transpose = X.T

    # Calculate regression coefficients.
    theta = np.linalg.pinv(X_transpose @ X) @ X_transpose @ y

    return theta


# ============================================================
# TESTING AND BENCHMARKING
# Runs only when this file is executed directly.
# ============================================================

if __name__ == "__main__":

    print("=" * 50)
    print("WEEK 2: NUMPY VECTORIZATION CHALLENGE")
    print("Student USN:", STUDENT_USN)
    print("=" * 50)


    # --------------------------------------------------------
    # TASK 1: PERFORMANCE BENCHMARK
    # --------------------------------------------------------

    print("\nTASK 1: EUCLIDEAN DISTANCE")

    # Create two arrays containing 500,000 elements each.
    A = np.arange(500_000, dtype=float)
    B = np.arange(500_000, dtype=float) + 10

    # Measure Python loop execution time.
    loop_time = timeit.timeit(
        lambda: euclidean_distance_loop(A, B),
        number=3
    )

    # Measure NumPy vectorized execution time.
    vectorized_time = timeit.timeit(
        lambda: euclidean_distance_vectorized(A, B),
        number=3
    )

    # Calculate performance improvement.
    speedup = loop_time / vectorized_time

    print("Loop distance:", euclidean_distance_loop(A, B))
    print("Vectorized distance:", euclidean_distance_vectorized(A, B))
    print("Loop execution time:", round(loop_time, 6), "seconds")
    print("Vectorized execution time:", round(vectorized_time, 6), "seconds")
    print("Speedup:", round(speedup, 2), "x")


    # --------------------------------------------------------
    # TASK 2: PAIRWISE DISTANCE MATRIX
    # --------------------------------------------------------

    print("\nTASK 2: PAIRWISE DISTANCE MATRIX")

    X = np.array([
        [1, 2],
        [4, 6],
        [7, 8]
    ])

    print(pairwise_distance_matrix(X))


    # --------------------------------------------------------
    # TASK 3: ORDINARY LEAST SQUARES
    # --------------------------------------------------------

    print("\nTASK 3: ORDINARY LEAST SQUARES")

    # First column represents the intercept.
    X_ols = np.array([
        [1, 1],
        [1, 2],
        [1, 3],
        [1, 4]
    ])

    y = np.array([3, 5, 7, 9])

    print("Regression weights:", fit_ols(X_ols, y))

    print("\nAll three tasks executed successfully.")
