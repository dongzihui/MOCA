# Development date: 2024/9/20


import numpy as np

from ..cage import Cage
from ..vertices import NonLinearVertex, LinearVertex
from ...topology_graph import Edge

class M4L2_squareDong(Cage):
    _vertex_prototypes = (
        #Metal positions
        NonLinearVertex(0, [-1.5, -1.5, 0]),
        NonLinearVertex(1, [-1.5, 1.5, 0]),
        NonLinearVertex(2, [1.5, -1.5, 0]),
        NonLinearVertex(3, [1.5, 1.5, 0]),
        #Ligand center positions
        NonLinearVertex(4, [0, 0, 1]),
        NonLinearVertex(5, [0, 0, -1]),
    )

    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[4]),
        Edge(1, _vertex_prototypes[0], _vertex_prototypes[5]),

        Edge(2, _vertex_prototypes[1], _vertex_prototypes[4]),
        Edge(3, _vertex_prototypes[1], _vertex_prototypes[5]),

        Edge(4, _vertex_prototypes[2], _vertex_prototypes[4]),
        Edge(5, _vertex_prototypes[2], _vertex_prototypes[5]),

        Edge(6, _vertex_prototypes[3], _vertex_prototypes[4]),
        Edge(7, _vertex_prototypes[3], _vertex_prototypes[5]),
    )

    _num_windows = 4
    _num_window_types = 1
