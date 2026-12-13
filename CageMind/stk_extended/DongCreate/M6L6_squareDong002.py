# Development date: 2024/9/14


"""
M6L6 SquareDong
===========

"""

from ..cage import Cage
from ..vertices import LinearVertex
from ...topology_graph import Edge, NullOptimizer
from ....reactions import GenericReactionFactory


class M6L6_squareDong002(Cage):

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
            building_blocks = {corners: (6, 7, 8, 9, 10, 11)}

        if isinstance(linkers, dict):
            linkers_dict = linkers
        else:
            linkers_dict = {linkers: (0, 1, 2, 3, 4, 5)}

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

    _vertex_prototypes = (
        #Ligand placement
        LinearVertex(0, [2, 0, 0]),
        LinearVertex(1, [1, -1.73, 0]),
        LinearVertex(2, [-1, -1.73, 0]),
        LinearVertex(3, [-2, 0, 0]),
        LinearVertex(4, [-1, 1.73, 0]),
        LinearVertex(5, [1, 1.73, 0]),

        # Metal nodes placed at the midpoints
        LinearVertex(6, [1.5, -0.87, 0], False),
        LinearVertex(7, [0, -1.73, 0], False),
        LinearVertex(8, [-1.5, -0.87, 0], False),
        LinearVertex(9, [-1.5, 0.87, 0], False),
        LinearVertex(10, [0, 1.73, 0], False),
        LinearVertex(11, [1.5, 0.87, 0], False),
    )

    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[6]),
        Edge(1, _vertex_prototypes[1], _vertex_prototypes[6]),

        Edge(2, _vertex_prototypes[1], _vertex_prototypes[7]),
        Edge(3, _vertex_prototypes[2], _vertex_prototypes[7]),

        Edge(4, _vertex_prototypes[2], _vertex_prototypes[8]),
        Edge(5, _vertex_prototypes[3], _vertex_prototypes[8]),

        Edge(6, _vertex_prototypes[3], _vertex_prototypes[9]),
        Edge(7, _vertex_prototypes[4], _vertex_prototypes[9]),

        Edge(8, _vertex_prototypes[4], _vertex_prototypes[10]),
        Edge(9, _vertex_prototypes[5], _vertex_prototypes[10]),

        Edge(10, _vertex_prototypes[5], _vertex_prototypes[11]),
        Edge(11, _vertex_prototypes[0], _vertex_prototypes[11]),
    )

    _num_windows = 1
    _num_window_types = 1
#demo019