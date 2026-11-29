import numpy as np

# Sample grayscale image
image = np.array([
    [10, 10, 10, 10, 10],
    [10, 10, 50, 50, 10],
    [10, 10, 50, 50, 10],
    [10, 10, 50, 50, 10],
    [10, 10, 10, 10, 10]
])

# Apply Sobel filter using 2D slicing

# Horizontal brightness changes
Gx = (
    -image[:-2, :-2] + image[:-2, 2:]
    - 2 * image[1:-1, :-2] + 2 * image[1:-1, 2:]
    - image[2:, :-2] + image[2:, 2:]
)

# Vertical brightness changes
Gy = (
    image[:-2, :-2] + 2 * image[:-2, 1:-1] + image[:-2, 2:]
    - image[2:, :-2] - 2 * image[2:, 1:-1] - image[2:, 2:]
)

# Combine both directions
edges = np.sqrt(Gx**2 + Gy**2)

print("Edge strength:")
print(edges)