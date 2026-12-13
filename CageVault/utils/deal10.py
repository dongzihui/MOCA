from __future__ import print_function   # if you are using Python 2
import dionysus as d
import numpy as np
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
# Note: points are 2D coordinates
def TDA_Analyse(points):
    ## Get the birth and death of points with topological structure; this is the persistence diagram
    persistence_brith = []# birth array
    persistence_death = []# death array
    Lifetime_sum = 0
    outstanding_num = 0
    persistence_timelist = []# persistence (lifetime) array
    f = d.fill_rips(points, 2, 1.)
    p = d.homology_persistence(f)
    dgms = d.init_diagrams(p, f)
    # print(dgms[1])
    for pt in dgms[1]:
        # print(pt.birth, pt.death)
        persistence_brith.append(pt.birth)
        persistence_death.append(pt.death)
        Lifetime_sum = Lifetime_sum + pt.death - pt.birth
        persistence_timelist.append(pt.death - pt.birth)
    # print(persistence_brith)
    # print(persistence_death)
    # Number of homology groups
    homology_persistence_num = len(persistence_brith)
    print('同调群个数')
    homology_persistence_num = float(homology_persistence_num)
    print(format(homology_persistence_num, '.3f'))
    # print(homology_persistence_num)
    # Sum of lifetimes
    print('寿命和')
    Lifetime_sum = float(Lifetime_sum)
    print(format(Lifetime_sum, '.3f'))
    # Average persistence
    print('平均持续时间')
    ave_persistence_time = Lifetime_sum / homology_persistence_num
    ave_persistence_time = float(ave_persistence_time)
    print(format(ave_persistence_time, '.3f'))
    # Maximum persistence
    pt = max(dgms[1], key = lambda pt: pt.death - pt.birth)
    print('最大持续时间')
    max_persistence_time = pt.death - pt.birth
    max_persistence_time = float(max_persistence_time)
    print(format(max_persistence_time, '.3f'))
    # Number of significant features
    outstanding_tag = max_persistence_time * 0.5
    for persistence_time in persistence_timelist:
        if persistence_time >= outstanding_tag:
            outstanding_num = outstanding_num + 1
    print('显著特征个数')
    outstanding_num = float(outstanding_num)
    print(format(outstanding_num, '.3f'))
    x3 = []
    y3 = []
    for p in dgms[1]:
        # print(p)
        # print(p.birth)
        # print(type(p.birth))
        x3.append(p.birth)
        y3.append(p.death)

    # Output the figure
    # d.plot.plot_diagram(dgms[1], show = True)# Generate the persistence diagram and output it as an image
    # d.plot.plot_bars(dgms[1], show = True)# Bar chart
    TDA_result = []
    TDA_result.append(homology_persistence_num)
    TDA_result.append(Lifetime_sum)
    TDA_result.append(ave_persistence_time)
    TDA_result.append(max_persistence_time)
    TDA_result.append(outstanding_num)
    return TDA_result


# Convert multi-dimensional data into 2D data
def ThreeD_PCA_2D(ThreeD):
    # Compute the minimum and maximum of the data
    min_val = np.min(ThreeD)
    max_val = np.max(ThreeD)

    # To ensure the normalized values are positive, choose a positive scaling range
    # Here we scale the data to the range (0.1, 0.9), but you can adjust it as needed
    scale_min = 0.001
    scale_max = 1

    # Normalize while ensuring the results are positive
    # First, linearly scale the data to the range [0, 1] (ignoring negative values)
    # Then map this range linearly to (scale_min, scale_max)
    normalized_coordinates = (scale_min + (scale_max - scale_min)
                              * (ThreeD - min_val) / (max_val - min_val))
    pca = PCA(n_components=2)
    TWOD = pca.fit_transform(normalized_coordinates)
    # pca.fit(ThreeD)
    # TWOD = pca.transform(ThreeD)
    return TWOD

# Example
# ThreeD2 = np.array([[84,65,61,72,79,81],[64,77,77,76,55,70],[65,67,63,49,57,67],[74,80,69,75,63,74],[66,86,36,70,66,32],[77,11,20,33,53,10],[92,54,62,25,34,49],[86,56,62,61,34,39],[73,56,26,46,53,64]])
# ThreeD2 = np.random.random((100, 3))  ## Randomly generated data; needs to be replaced
# ThreeD2 = np.array([[0.06508049,0.24850796],[0.13318455,0.17471358],[0.27782734,0.17451224],[0.33170666,0.05081527],[0.32160079,-0.00178967],[0.38131828,-0.11495952],[0.43077333,-0.13965519],[0.50611238,-0.25176309],[0.40272302,-0.03443907],[0.44514457,-0.01588998],[0.06479402,0.10116357],[-0.06885275,0.10125162],[-0.13702364,0.1748841],[-0.28168432,0.17488753],[-0.33588812,0.05153198],[-0.32407293,-0.00137844],[-0.38211942,-0.11541106],[-0.43468324,-0.13908747],[-0.49863216,-0.25725529],[-0.40527408,-0.03498604],[-0.44323179,-0.01957234],[-0.0686696,0.24858676],[0.11567829,0.30666059],[0.31125471,0.20424037],[0.31520875,0.24520656],[0.27190469,0.04610887],[0.39212025,-0.18079427],[0.60717392,-0.22903665],[0.491998,-0.27947912],[0.47817554,-0.33153567],[0.11540551,0.04282619],[-0.11958966,0.042987],[-0.31539917,0.2042747],[-0.31871305,0.24595122],[-0.27317762,0.0462584],[-0.38970833,-0.18252559],[-0.42775484,-0.32367324],[-0.54324635,-0.29905217],[-0.57237439,-0.23988304],[-0.11908963,0.30679841]])
# TWOD = ThreeD_PCA_2D(ThreeD2)
# TDA_Analyse(TWOD)