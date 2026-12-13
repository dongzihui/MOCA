# Development date: 2024/9/23


"""
M3L3 SquareDong003
===========

"""
import numpy as np
from ..cage import Cage
from ..vertices import LinearVertex
from ...topology_graph import Edge, NullOptimizer
from ....reactions import GenericReactionFactory


class M3L3_squareDong003(Cage):

    def __init__(
        self,
        corners,
        linkers,
        vertex_alignments=None,
        reaction_factory=GenericReactionFactory(),
        num_processes=1,
        optimizer=NullOptimizer(),
    ):

        if isinstance(corners, dict):
            building_blocks = corners
        else:
            building_blocks = {corners: (3, 4, 5)}

        if isinstance(linkers, dict):
            linkers_dict = linkers
        else:
            linkers_dict = {linkers: (0, 1, 2)}

        building_blocks.update(
            (building_block, vertices)
            for building_block, vertices in linkers_dict.items()
        )

        super().__init__(
            building_blocks,
            vertex_alignments=vertex_alignments,
            reaction_factory=reaction_factory,
            num_processes=num_processes,
            optimizer=optimizer,
        )

    _x = 2*np.sqrt(3)/4
    _y = 2

    #Ligands at the vertices
    _vertex_prototypes = (
        LinearVertex(0, [0, _x, 0]),
        LinearVertex(1, [_y/2, -_x, 0]),
        LinearVertex(2, [-_y/2, -_x, 0]),
    )
    # Nodes at the centers
    _vertex_prototypes = (
        *_vertex_prototypes,

        LinearVertex.init_at_center(
            id=3,
            vertices=(_vertex_prototypes[0], _vertex_prototypes[1]),
        ),
        LinearVertex.init_at_center(
            id=4,
            vertices=(_vertex_prototypes[1], _vertex_prototypes[2]),
        ),
        LinearVertex.init_at_center(
            id=5,
            vertices=(_vertex_prototypes[2], _vertex_prototypes[0]),
        ),
    )

    _edge_prototypes = (
        Edge(0, _vertex_prototypes[3], _vertex_prototypes[0]),
        Edge(1, _vertex_prototypes[3], _vertex_prototypes[1]),

        Edge(2, _vertex_prototypes[4], _vertex_prototypes[1]),
        Edge(3, _vertex_prototypes[4], _vertex_prototypes[2]),

        Edge(4, _vertex_prototypes[5], _vertex_prototypes[0]),
        Edge(5, _vertex_prototypes[5], _vertex_prototypes[2]),

    )

    _num_windows = 1
    _num_window_types = 1
#Example demo017