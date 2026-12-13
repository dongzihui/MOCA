# Development date: 2024/9/13


from ..cage import Cage
from ..vertices import NonLinearVertex
from ...topology_graph import Edge


class M8L12CubeDong(Cage):
    # Cube framework
    _vertex_prototypes = (
        NonLinearVertex(
            id=0,
            position=[1, 1, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=1,
            position=[1, -1, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=2,
            position=[-1, -1, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=3,
            position=[-1, 1, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=4,
            position=[1, 1, -1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=5,
            position=[1, -1, -1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=6,
            position=[-1, -1, -1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=7,
            position=[-1, 1, -1],
            use_neighbor_placement=False,
        ),
    )
    # Ligand center positions
    _vertex_prototypes = (
        *_vertex_prototypes,

        NonLinearVertex(
            id=8,
            position=[1, 0, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=9,
            position=[0, -1, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=10,
            position=[-1, 0, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=11,
            position=[0, 1, 1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=12,
            position=[1, 0, -1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=13,
            position=[0, -1, -1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=14,
            position=[-1, 0, -1],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=15,
            position=[0, 1, -1],
            use_neighbor_placement=False,
        ),

        NonLinearVertex(
            id=16,
            position=[1, -1, 0],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=17,
            position=[1, 1, 0],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=18,
            position=[-1, 1, 0],
            use_neighbor_placement=False,
        ),
        NonLinearVertex(
            id=19,
            position=[-1, -1, 0],
            use_neighbor_placement=False,
        ),
    )
    # Edges connecting ligands and nodes
    _edge_prototypes = (
        Edge(0, _vertex_prototypes[0], _vertex_prototypes[8]),
        Edge(1, _vertex_prototypes[1], _vertex_prototypes[8]),

        Edge(2, _vertex_prototypes[1], _vertex_prototypes[9]),
        Edge(3, _vertex_prototypes[2], _vertex_prototypes[9]),

        Edge(4, _vertex_prototypes[2], _vertex_prototypes[10]),
        Edge(5, _vertex_prototypes[3], _vertex_prototypes[10]),

        Edge(6, _vertex_prototypes[0], _vertex_prototypes[11]),
        Edge(7, _vertex_prototypes[3], _vertex_prototypes[11]),

        Edge(8, _vertex_prototypes[4], _vertex_prototypes[12]),
        Edge(9, _vertex_prototypes[5], _vertex_prototypes[12]),

        Edge(10, _vertex_prototypes[5], _vertex_prototypes[13]),
        Edge(11, _vertex_prototypes[6], _vertex_prototypes[13]),

        Edge(12, _vertex_prototypes[6], _vertex_prototypes[14]),
        Edge(13, _vertex_prototypes[7], _vertex_prototypes[14]),

        Edge(12, _vertex_prototypes[7], _vertex_prototypes[15]),
        Edge(13, _vertex_prototypes[4], _vertex_prototypes[15]),

        Edge(14, _vertex_prototypes[1], _vertex_prototypes[16]),
        Edge(15, _vertex_prototypes[5], _vertex_prototypes[16]),

        Edge(16, _vertex_prototypes[0], _vertex_prototypes[17]),
        Edge(17, _vertex_prototypes[4], _vertex_prototypes[17]),

        Edge(18, _vertex_prototypes[3], _vertex_prototypes[18]),
        Edge(19, _vertex_prototypes[7], _vertex_prototypes[18]),

        Edge(20, _vertex_prototypes[2], _vertex_prototypes[19]),
        Edge(21, _vertex_prototypes[6], _vertex_prototypes[19]),

        Edge(22, _vertex_prototypes[6], _vertex_prototypes[20]),
        Edge(23, _vertex_prototypes[2], _vertex_prototypes[20]),
    )
    _num_windows = 4
    _num_window_types = 1