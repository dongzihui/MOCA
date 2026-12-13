# Compute the centroid of the graph and translate the graph to the coordinate origin

import numpy as np

def calculate_centroid(vertices):
    """
    Compute the centroid of the shape.

    Parameters:
    vertices (numpy.ndarray): An array of shape (n, 3) containing the coordinates of all vertices.

    Returns:
    numpy.ndarray: The coordinates of the centroid.
    """
    centroid = np.mean(vertices, axis=0)
    return centroid


def translate_to_origin(vertices, centroid):
    """
    Translate the shape to the origin so that the centroid lies at the origin.

    Parameters:
    vertices (numpy.ndarray): An array of shape (n, 3) containing the coordinates of all vertices.
    centroid (numpy.ndarray): The coordinates of the centroid.

    Returns:
    numpy.ndarray: The translated vertex coordinates.
    """
    translated_vertices = vertices - centroid
    return translated_vertices


# Example vertex coordinates (modify as needed)
vertices = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
    # Add more vertices...
])

# Compute the centroid
centroid = calculate_centroid(vertices)
print(f"重心坐标: {centroid}")

# Translate the graph to the origin
translated_vertices = translate_to_origin(vertices, centroid)
print(f"平移后的顶点坐标:\n{translated_vertices}")