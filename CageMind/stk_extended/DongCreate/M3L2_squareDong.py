# Development date: 2024/9/19

#This code is for the Oreo-sandwich type: tridentate ligands with three metals in the middle
import numpy as np

from ..cage import Cage
from ..vertices import NonLinearVertex, LinearVertex
from ...topology_graph import Edge


class M3L2_squareDong(Cage):
    _vertex_prototypes = (
        NonLinearVertex(0, [0, 2, 0]),
        NonLinearVertex(1, [-1.73, -1, 0]),
        NonLinearVertex(2, [1.73, -1, 0]),
        NonLinearVertex(3, [0, 0, 1]),
        NonLinearVertex(4, [0, 0, -1]),
    )

    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[3]),
        Edge(1, _vertex_prototypes[0], _vertex_prototypes[4]),

        Edge(2, _vertex_prototypes[1], _vertex_prototypes[3]),
        Edge(3, _vertex_prototypes[1], _vertex_prototypes[4]),

        Edge(4, _vertex_prototypes[2], _vertex_prototypes[3]),
        Edge(5, _vertex_prototypes[2], _vertex_prototypes[4]),
    )

    _num_windows = 3
    _num_window_types = 1
