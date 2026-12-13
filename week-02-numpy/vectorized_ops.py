
import numpy as np
import timeit


# ============================================================
# STUDENT DETAILS
# ============================================================

STUDENT_USN = "01FE25BAR047"


def get_student_seed(usn):
    """Generate a consistent integer seed from the student's USN."""
    return sum(ord(char) for char in str(usn))


# ============================================================
# TASK 1: EUCLIDEAN DISTANCE
# ============================================================

def euclidean_distance_loop(a, b):
    """Calculate Euclidean distance using a Python loop."""
    total = 0

    for x, y in zip(a, b):
        total += (x - y) ** 2

    return total ** 0.5


def euclidean_distance_vectorized(a, b):
    """Calculate Euclidean distance using NumPy vectorization."""
    a = np.asarray(a)
    b = np.asarray(b)

    if a.shape != b.shape:
        raise ValueError("Both arrays must have the same shape.")

    return np.linalg.norm(a - b)


# ============================================================
# TASK 2: PAIRWISE DISTANCE MATRIX
# ============================================================

def pairwise_distance_matrix(X):
    """Calculate Euclidean distances between all pairs of rows."""
    X = np.asarray(X)

    if X.ndim != 2:
        raise ValueError("Input must be a 2D array.")

    differences = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    distance_matrix = np.linalg.norm(differences, axis=2)

    return distance_matrix


# ============================================================
# TASK 3: ORDINARY LEAST SQUARES (OLS)
# ============================================================

def fit_ols(X, y):
    """Calculate OLS regression weights using the pseudoinverse."""
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("X must be 2D and y must be 1D.")

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples.")

    X_transpose = X.T
    theta = np.linalg.pinv(X_transpose @ X) @ X_transpose @ y

    return theta


# ============================================================
# TESTING AND BENCHMARKING
# ============================================================

if __name__ == "__main__":

    print("=" * 50)
    print("WEEK 2: NUMPY VECTORIZATION CHALLENGE")
    print("Student USN:", STUDENT_USN)
    print("=" * 50)

    # TASK 1: PERFORMANCE BENCHMARK

    print("\nTASK 1: EUCLIDEAN DISTANCE")

    A = np.arange(500_000, dtype=float)
    B = np.arange(500_000, dtype=float) + 10

    loop_time = timeit.timeit(
        lambda: euclidean_distance_loop(A, B),
        number=3
    )

    vectorized_time = timeit.timeit(
        lambda: euclidean_distance_vectorized(A, B),
        number=3
    )

    speedup = loop_time / vectorized_time

    print("Loop distance:", euclidean_distance_loop(A, B))
    print("Vectorized distance:", euclidean_distance_vectorized(A, B))
    print("Loop execution time:", round(loop_time, 6), "seconds")
    print("Vectorized execution time:", round(vectorized_time, 6), "seconds")
    print("Speedup:", round(speedup, 2), "x")

    # TASK 2: PAIRWISE DISTANCE MATRIX

    print("\nTASK 2: PAIRWISE DISTANCE MATRIX")

    X = np.array([
        [1, 2],
        [4, 6],
        [7, 8]
    ])

    print(pairwise_distance_matrix(X))

    # TASK 3: ORDINARY LEAST SQUARES

    print("\nTASK 3: ORDINARY LEAST SQUARES")

    X_ols = np.array([
        [1, 1],
        [1, 2],
        [1, 3],
        [1, 4]
    ])

    y = np.array([3, 5, 7, 9])

    print("Regression weights:", fit_ols(X_ols, y))

    print("\nAll three tasks executed successfully.")
