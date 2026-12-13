# Development date: 2024/9/20

import numpy as np

from ..cage import Cage
from ..vertices import NonLinearVertex, LinearVertex
from ...topology_graph import Edge

class M5L2_squareDong(Cage):
    _vertex_prototypes = (
        #Metal positions
        NonLinearVertex(0, [0.75, -1.03, 0]),
        NonLinearVertex(1, [-0.75, -1.03, 0]),
        NonLinearVertex(2, [-1.21, 0.39, 0]),
        NonLinearVertex(3, [0, 1.28, 0]),
        NonLinearVertex(4, [1.21, 0.39, 0]),
        #Ligand center positions
        NonLinearVertex(5, [0, 0, 1]),
        NonLinearVertex(6, [0, 0, -1]),
    )

    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[5]),
        Edge(1, _vertex_prototypes[0], _vertex_prototypes[6]),

        Edge(2, _vertex_prototypes[1], _vertex_prototypes[5]),
        Edge(3, _vertex_prototypes[1], _vertex_prototypes[6]),

        Edge(4, _vertex_prototypes[2], _vertex_prototypes[5]),
        Edge(5, _vertex_prototypes[2], _vertex_prototypes[6]),

        Edge(6, _vertex_prototypes[3], _vertex_prototypes[5]),
        Edge(7, _vertex_prototypes[3], _vertex_prototypes[6]),

        Edge(8, _vertex_prototypes[4], _vertex_prototypes[5]),
        Edge(9, _vertex_prototypes[4], _vertex_prototypes[6]),
    )

    _num_windows = 5
    _num_window_types = 1