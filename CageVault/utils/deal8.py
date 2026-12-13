# Integrate the vector data and unify the length

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from pylab import mpl
from sklearn.preprocessing import StandardScaler
mpl.use('nbAgg')
import numpy as np
import seaborn as sns
import mplcyberpunk
from scipy.spatial import Delaunay

# Input: translated coordinate array translated_vertices, 3*n -> n*3
# Adjacency-euclidean distance matrix adj_matrix_distance, n*n
# Atomic number array atomic_chemnum_list, 1*n
def getAtomAnalysisInfo(x,y, z, adj_matrix_distance, atomic_chemnum_list):
    atomic_chemnum_list_T = atomic_chemnum_list.T
    print(atomic_chemnum_list_T.shape)
    A = np.matmul(atomic_chemnum_list_T, x)#N*N
    # print(A.shape)
    y_T = y.T
    # print(y_T.shape)
    B = np.matmul(A, y_T)#n*1
    C = np.matmul(B, z)#n*n
    D = np.matmul(C, adj_matrix_distance)#n*n
    # print(C.shape)
    # print('Final result')
    # print(D)
    return D

# Reduce the dimensionality of the computed matrix data, then visualize it
def getAfterPCAInfo(fristData):
    # Initialize the PCA object and specify the number of principal components to keep (1 here)
    pca = PCA(n_components=1)

    # Apply PCA dimensionality reduction to the data
    X_pca = pca.fit_transform(fristData)
    # Normalize
    X_standardized = []
    for x in X_pca:
        # numpy>=2 no longer supports float(single-element array); extract the scalar first
        x = float(np.ravel(x)[0] - np.min(X_pca)) / (np.max(X_pca) - np.min(X_pca))
        X_standardized.append(x)

    # Print the reduced data (12x2)
    # print("Data after dimensionality reduction:")
    # print(X_standardized)

    # Data positions (x-axis)
    x = np.arange(len(X_standardized))
    # Plot the curve

    # Use the cyberpunk style
    # plt.style.use('cyberpunk')
    # plt.style.use('bmh')
    plt.figure(figsize=(8, 8))
    # Plot the curve
    # plt.scatter(x, X_standardized, marker='o', markersize=3)
    plt.plot(x, X_standardized, marker='o', markersize=2)
    # mplcyberpunk.make_scatter_glow()
    # Glow effect + gradient fill
    mplcyberpunk.add_gradient_fill(alpha_gradientglow=0.5, gradient_start='zero')

    # Add the title and labels
    plt.title('Molecule Curve')
    plt.xlabel('Atom id')
    plt.ylabel('Value')
    plt.legend(labels=['characteristic strength'])

    # Show the grid
    plt.grid(False)
    ax = plt.gca()  # Get the current axis
    ax.spines['bottom'].set_linewidth(1.5)  # Set the line width of the bottom axis
    ax.spines['left'].set_linewidth(1.5)  # Set the line width of the left axis
    ax.spines['top'].set_color('none')  # Hide the top axis
    ax.spines['right'].set_color('none')  # Hide the right axis
    ax.spines['bottom'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.xaxis.set_tick_params(width=1, length=5)  # Set the width and length of the x-axis tick marks
    ax.yaxis.set_tick_params(width=1, length=5)  # Set the width and length of the y-axis tick marks
    # Set the axis ranges
    plt.xlim(0, 50)
    plt.ylim(-1, 1.1)
    # Adjust the layout so labels are not cut off
    plt.tight_layout()
    plt.savefig("MoleculeCurve001.png")

# New digital signature
# def DigitalSignature(fristData):
#     # Initialize the PCA object and specify the number of principal components to keep (2 here)
#     pca = PCA(n_components=2)
#
#     # Apply PCA dimensionality reduction to the data
#     X_pca = pca.fit_transform(fristData)
#     # Normalize
#     min_vals =np.amin(X_pca, axis=0)
#     max_vals =np.amax(X_pca,axis=0)
#     X_standardized = (X_pca - min_vals) / (max_vals - min_vals)
#
#     # Define the x values
#
#     # Perform Delaunay triangulation
#     tri = Delaunay(X_standardized)
