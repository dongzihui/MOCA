# Development date: 2024/9/5

#Must be placed at specific positions
import numpy as np

from ..cage import Cage
from ..vertices import NonLinearVertex, LinearVertex
from ...topology_graph import Edge


class M2L3LanternDong(Cage):
    _vertex_prototypes = (
        NonLinearVertex(0, [0, 0.5, 0]),
        NonLinearVertex(1, [0, -0.5, 0]),

        LinearVertex(2, [0, 0, -1], False),
        LinearVertex(3, [0.866, 0, 0.5], False),
        LinearVertex(4, [-0.866, 0, 0.5], False),
    )
    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[2]),
        Edge(1, _vertex_prototypes[0], _vertex_prototypes[3]),
        Edge(2, _vertex_prototypes[0], _vertex_prototypes[4]),

        Edge(3, _vertex_prototypes[1], _vertex_prototypes[2]),
        Edge(4, _vertex_prototypes[1], _vertex_prototypes[3]),
        Edge(5, _vertex_prototypes[1], _vertex_prototypes[4]),
    )
    _num_windows = 3
    _num_window_types = 1