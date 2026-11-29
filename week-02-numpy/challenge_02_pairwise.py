import numpy as np

# Create points
points = np.array([
    [1, 2],
    [4, 6],
    [7, 8]
])

# Calculate pairwise differences using broadcasting
differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]

# Calculate Euclidean distances
distance_matrix = np.linalg.norm(differences, axis=2)

print("Pairwise distance matrix:")
print(distance_matrix)