# Development date: 2024/9/13


from ..metal_complex import MetalComplex
from ..vertices import MetalVertex, BiDentateLigandVertex
from ...topology_graph import Edge
#Note: the first ligand connection must be fixed with no positional variation; otherwise a single connection will swing easily, shifting the centroid and changing the initial positions
#This code is for 3-coordinate geometry with three bonds at 90 degrees

class trihedronDong002(MetalComplex):
    _metal_vertex_prototypes = (
        MetalVertex(0, [0, 0, 0]),
    )
    _ligand_vertex_prototypes = (
        BiDentateLigandVertex(1, [0, 2.5, 0]),
        BiDentateLigandVertex(2, [2.5, 0, 0]),
        BiDentateLigandVertex(3, [0, 0, 2.5]),
    )
    _edge_prototypes = (
        Edge(
            id=0,
            vertex1=_metal_vertex_prototypes[0],
            vertex2=_ligand_vertex_prototypes[0],
            position=[-5, 0, 0],#the edge direction here is (0, 0, 1) and must be counteracted
        ),
        Edge(
            id=1,
            vertex1=_metal_vertex_prototypes[0],
            vertex2=_ligand_vertex_prototypes[1],
            position=[-2, -5, 0],#the edge direction here is (1, 0, 2) and must be counteracted
        ),
        Edge(
            id=2,
            vertex1=_metal_vertex_prototypes[0],
            vertex2=_ligand_vertex_prototypes[2],
            position=[-18, 0, -6],#the edge direction here is (2, 0, 3) and must be counteracted
        ),
    )