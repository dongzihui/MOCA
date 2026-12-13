# Development date: 2024/9/20

# Development date: 2024/9/20

import numpy as np

from ..cage import Cage
from ..vertices import NonLinearVertex, LinearVertex
from ...topology_graph import Edge

class M6L2_squareDong(Cage):
    _vertex_prototypes = (
        #Metal positions
        NonLinearVertex(0, [2, 0, 0]),
        NonLinearVertex(1, [1, -1.73, 0]),
        NonLinearVertex(2, [-1, -1.73, 0]),
        NonLinearVertex(3, [-2, 0, 0]),
        NonLinearVertex(4, [-1, 1.73, 0]),
        NonLinearVertex(5, [1, 1.73, 0]),
        #Ligand center positions
        NonLinearVertex(6, [0, 0, 1]),
        NonLinearVertex(7, [0, 0, -1]),
    )

    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[6]),
        Edge(1, _vertex_prototypes[0], _vertex_prototypes[7]),

        Edge(2, _vertex_prototypes[1], _vertex_prototypes[6]),
        Edge(3, _vertex_prototypes[1], _vertex_prototypes[7]),

        Edge(4, _vertex_prototypes[2], _vertex_prototypes[6]),
        Edge(5, _vertex_prototypes[2], _vertex_prototypes[7]),

        Edge(6, _vertex_prototypes[3], _vertex_prototypes[6]),
        Edge(7, _vertex_prototypes[3], _vertex_prototypes[7]),

        Edge(8, _vertex_prototypes[4], _vertex_prototypes[6]),
        Edge(9, _vertex_prototypes[4], _vertex_prototypes[7]),

        Edge(10, _vertex_prototypes[5], _vertex_prototypes[6]),
        Edge(11, _vertex_prototypes[5], _vertex_prototypes[7]),
    )

    _num_windows = 6
    _num_window_types = 1