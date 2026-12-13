import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Compute the Euclidean distance between two points
def euclidean_distance(point1, point2):
    distance = 0

    # Check whether the two points have the same number of dimensions
    if len(point1) != len(point2):
        raise ValueError("Points must have the same number of dimensions")

    # Sum the squared differences across dimensions
    for i in range(len(point1)):
        distance += math.pow(point1[i] - point2[i], 2)

    # Take the square root of the sum of squares
    distance = math.sqrt(distance)

    return distance

# point1 = [1, 2, 3]
# point2 = [4, 5, 6]
#
# distance = euclidean_distance(point1, point2)
# print(distance)
#
# # Create a new figure
# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')
#
# # Draw the line segment connecting the two points
# ax.plot([point1[0], point2[0]], [point1[1], point2[1]], [point1[2], point2[2]], color='b', linestyle='-')
# # Optionally draw the two points as well (the segment already connects them)
# ax.scatter([point1[0], point2[0]], [point1[1], point2[1]], [point1[2], point2[2]], c='r', marker='o')
#
# # Set the axis labels
# ax.set_xlabel('X Axis')
# ax.set_ylabel('Y Axis')
# ax.set_zlabel('Z Axis')
#
# # Set the axis ranges (optional)
# ax.set_xlim([0, 6])
# ax.set_ylim([0, 6])
# ax.set_zlim([0, 6])
#
# # Add text labels for the point coordinates
# ax.text(point1[0], point1[1], point1[2], f'({point1[0]}, {point1[1]}, {point1[2]})')
# ax.text(point2[0], point2[1], point2[2], f'({point2[0]}, {point2[1]}, {point2[2]})')
#
# # Show the figure
# plt.show()