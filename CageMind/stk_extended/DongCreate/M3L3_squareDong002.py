# Development date: 2024/9/23


"""
M3L3 SquareDong002
===========

"""
from ..cage import Cage
from ..vertices import LinearVertex
from ...topology_graph import Edge, NullOptimizer
from ....reactions import GenericReactionFactory


class M3L3_squareDong002(Cage):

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
            building_blocks = {corners: (0, 1, 2)}

        if isinstance(linkers, dict):
            linkers_dict = linkers
        else:
            linkers_dict = {linkers: (3, 4, 5)}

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
        #Metal node positions
        LinearVertex(0, [2, 0, 0]),
        LinearVertex(1, [-1, 1.73, 0]),
        LinearVertex(2, [-1, -1.73, 0]),

        #Ligand midpoint placement
        LinearVertex(3, [1, 1.73, 0], False),
        LinearVertex(4, [1, -1.73, 0], False),
        LinearVertex(5, [-2, 0, 0], False),
    )

    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[3]),
        Edge(1, _vertex_prototypes[0], _vertex_prototypes[4]),

        Edge(2, _vertex_prototypes[1], _vertex_prototypes[3]),
        Edge(3, _vertex_prototypes[1], _vertex_prototypes[5]),

        Edge(4, _vertex_prototypes[2], _vertex_prototypes[4]),
        Edge(5, _vertex_prototypes[2], _vertex_prototypes[5]),

    )

    _num_windows = 1
    _num_window_types = 1
#Example demo016