import numpy as np
import timeit

# Create two lists containing 100,000 numbers
A = list(range(100000))
B = list(range(100001, 200001))

# Convert lists into NumPy arrays
A_np = np.array(A)
B_np = np.array(B)


# Method 1: Pure Python
def distance_python():
    total = 0

    for a, b in zip(A, B):
        total += (b - a) ** 2

    return total ** 0.5


# Method 2: NumPy
def distance_numpy():
    return np.linalg.norm(B_np - A_np)


# Compare answers
print("Python distance:", distance_python())
print("NumPy distance:", distance_numpy())


# Measure execution time
python_time = timeit.timeit(distance_python, number=5)
numpy_time = timeit.timeit(distance_numpy, number=5)

print("\nPython execution time:", python_time)
print("NumPy execution time:", numpy_time)

# Compare speed
if python_time > numpy_time:
    print("\nNumPy is faster.")
else:
    print("\nPython is faster.")