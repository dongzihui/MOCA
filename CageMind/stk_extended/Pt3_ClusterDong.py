import numpy as np
import stk
from rdkit import Chem
from rdkit.Chem import Draw

class Pt3_ClusterVertex(stk.Vertex):
    def __init__(self, id, position):
        super().__init__(id, position)

    def clone(self):
        return Pt3_ClusterVertex(self.get_id(), self.get_position())

    def place_building_block(self, building_block, edges):
        return self._position + np.zeros((building_block.get_num_atoms(), 3))

    def map_functional_groups_to_edges(self, building_block, edges):
        fg_ids = range(building_block.get_num_functional_groups())
        return {fg_id: edge.get_id() for fg_id, edge in zip(fg_ids, edges)}

class Pt3_ClusterEdge(stk.Edge):
    def __init__(self, id, vertex1, vertex2):
        super().__init__(id, vertex1, vertex2)
        self._vertex1 = vertex1
        self._vertex2 = vertex2

    def clone(self):
        return Pt3_ClusterEdge(
            self.get_id(),
            self.get_vertex1().clone(),
            self.get_vertex2().clone()
        )

    def get_vertex1(self):
        return self._vertex1

    def get_vertex2(self):
        return self._vertex2

#Redefine a topology graph built from vertices and edges
class Pt3_ClusterTopologyGraph(stk.TopologyGraph):
    def __init__(self, building_block_vertices, edges):
        super().__init__(
            building_block_vertices=building_block_vertices,
            edges=edges,
            reaction_factory=stk.GenericReactionFactory(
                bond_orders={
                    frozenset({"Br", "C"}): 1, #Br-C is a single bond; use 2 for a Br=C double bond
                }
            ),
            construction_stages=(),
            optimizer=stk.NullOptimizer(),  # Use NullOptimizer
            num_processes=1,  # Set the num_processes parameter
            # scale_multiplier=1.0
        )

    def clone(self):
        return Pt3_ClusterTopologyGraph(
            building_block_vertices={
                building_block: [
                    vertex.clone() for vertex in vertices
                ]
                for building_block, vertices
                in self.get_building_block_vertices().items()
            },
            edges=[edge.clone() for edge in self.get_edges()],
        )

    def _get_scale(self, building_block_vertices):
        # Implement the actual scaling logic
        return 1.0

# Define the positions of the two seven-membered rings and the trinuclear metal cluster
positions = [
    (-4.38, 1, 4),#C positions of the upper seven-membered ring
    (-3.15, 2.8, 4),
    (-1.56, 3.25, 4),
    (0, 2, 4),
    (0, 0, 4),
    (-1.56, -1.25, 4),
    (-3.51, -0.8, 4),
    (-4.38, 1, 0),  # C positions of the lower seven-membered ring
    (-3.51, 2.8, 0),
    (-1.56, 3.25, 0),
    (0, 2, 0),
    (0, 0, 0),
    (-1.56, -1.25, 0),
    (-3.15, -0.8, 0),
    (-5.32, 1.06, 4.15),#H positions of the upper seven-membered ring
    (-4.03, 3.58, 4.3),
    (-1.38, 4.18, 4.23),
    (0.96, 2.54, 4.21),
    (0.85, -0.4, 4.15),
    (-1.41, -2.15, 4.14),
    (-4.01, -1.54, 4.14),
    (-5.32, 1.06, -0.14),#H positions of the lower seven-membered ring
    (-4.03, 3.58, -0.16),
    (-1.38, 4.18, -0.18),
    (0.96, 2.54, -0.16),
    (0.85, -0.4, -0.16),
    (-1.41, -2.15, -0.26),
    (-4.01, -1.54, -0.16),
    (-4.53, 1.01, 2),  # H positions of the central metal triangle
    (-0.98, 3.15, 2),
    (-0.66, -0.78, 2),
    (-3.44, 0.99, 2),  # Positions of the central metal triangle
    (-1.54, 2.3, 2),
    (-1.36, 0, 2)
]

#Position the vertices and edges (gold and sulfur positions) as a tetrahedral structure
#Input: two BuildingBlocks; output: a molecule
def Pt3_ClusterPosition(bb1, bb2, bb3):
    vertices = [Pt3_ClusterVertex(i, positions[i]) for i in range(34)]
    edges = [
        Pt3_ClusterEdge(0, vertices[0], vertices[1]),  # Upper seven-membered ring C connections
        Pt3_ClusterEdge(1, vertices[1], vertices[2]),
        Pt3_ClusterEdge(2, vertices[2], vertices[3]),
        Pt3_ClusterEdge(3, vertices[3], vertices[4]),
        Pt3_ClusterEdge(4, vertices[4], vertices[5]),
        Pt3_ClusterEdge(5, vertices[5], vertices[6]),
        Pt3_ClusterEdge(6, vertices[6], vertices[0]),
        Pt3_ClusterEdge(7, vertices[0], vertices[14]),  # Upper seven-membered ring H connections
        Pt3_ClusterEdge(8, vertices[1], vertices[15]),
        Pt3_ClusterEdge(9, vertices[2], vertices[16]),
        Pt3_ClusterEdge(10, vertices[3], vertices[17]),
        Pt3_ClusterEdge(11, vertices[4], vertices[18]),
        Pt3_ClusterEdge(12, vertices[5], vertices[19]),
        Pt3_ClusterEdge(13, vertices[6], vertices[20]),
        Pt3_ClusterEdge(14, vertices[7], vertices[8]),  # Lower seven-membered ring C connections
        Pt3_ClusterEdge(15, vertices[8], vertices[9]),
        Pt3_ClusterEdge(16, vertices[9], vertices[10]),
        Pt3_ClusterEdge(17, vertices[10], vertices[11]),
        Pt3_ClusterEdge(18, vertices[11], vertices[12]),
        Pt3_ClusterEdge(19, vertices[12], vertices[13]),
        Pt3_ClusterEdge(20, vertices[13], vertices[7]),
        Pt3_ClusterEdge(21, vertices[7], vertices[21]),  # Lower seven-membered ring H connections
        Pt3_ClusterEdge(22, vertices[8], vertices[22]),
        Pt3_ClusterEdge(23, vertices[9], vertices[23]),
        Pt3_ClusterEdge(24, vertices[10], vertices[24]),
        Pt3_ClusterEdge(25, vertices[11], vertices[25]),
        Pt3_ClusterEdge(26, vertices[12], vertices[26]),
        Pt3_ClusterEdge(27, vertices[13], vertices[27]),
        Pt3_ClusterEdge(28, vertices[31], vertices[32]),  # Metal triangle connections
        Pt3_ClusterEdge(29, vertices[32], vertices[33]),
        Pt3_ClusterEdge(30, vertices[33], vertices[31]),
        Pt3_ClusterEdge(31, vertices[31], vertices[28]),  # Metal triangle H connections
        Pt3_ClusterEdge(32, vertices[32], vertices[29]),
        Pt3_ClusterEdge(33, vertices[33], vertices[30]),
        Pt3_ClusterEdge(34, vertices[31], vertices[6]),  # Connections between the metal triangle and upper C
        Pt3_ClusterEdge(35, vertices[31], vertices[0]),
        Pt3_ClusterEdge(36, vertices[31], vertices[1]),
        Pt3_ClusterEdge(37, vertices[32], vertices[2]),
        Pt3_ClusterEdge(38, vertices[32], vertices[3]),
        Pt3_ClusterEdge(39, vertices[33], vertices[5]),
        Pt3_ClusterEdge(40, vertices[33], vertices[4]),
        Pt3_ClusterEdge(41, vertices[31], vertices[7]),  # Connections between the metal triangle and lower C
        Pt3_ClusterEdge(42, vertices[31], vertices[13]),
        Pt3_ClusterEdge(43, vertices[32], vertices[8]),
        Pt3_ClusterEdge(44, vertices[32], vertices[9]),
        Pt3_ClusterEdge(45, vertices[32], vertices[10]),
        Pt3_ClusterEdge(46, vertices[33], vertices[12]),
        Pt3_ClusterEdge(47, vertices[33], vertices[11])
    ]

    tg = Pt3_ClusterTopologyGraph(
        building_block_vertices={
            bb1: vertices[:14],  # Upper seven-membered ring C connections
            bb2: vertices[14:31],  # Upper seven-membered ring H connections
            bb3: vertices[31:34]  # Metal triangle connections
        },
        edges=edges
    )

    # Build the molecule
    molecule = stk.ConstructedMolecule(tg)
    return molecule

#Instantiate
bb1 = stk.BuildingBlock(
    smiles='[C+4]',
    functional_groups=(
        stk.SingleAtom(stk.C(0, charge=4))
        for i in range(4)
    ),
)
bb2 = stk.BuildingBlock(
    smiles='[H+1]',
    functional_groups=(
        stk.SingleAtom(stk.H(0, charge=1))
        for k in range(1)
    ),
)
bb3 = stk.BuildingBlock(
    smiles='[Pt+2]',
    functional_groups=(
        stk.SingleAtom(stk.Pt(0, charge=2))
        for j in range(8)
    ),
)
molecule = Pt3_ClusterPosition(bb1, bb2, bb3)

def Pt3_Assembly():
    bb1 = stk.BuildingBlock(
        smiles='[C+4]',
        functional_groups=(
            stk.SingleAtom(stk.C(0, charge=4))
            for i in range(4)
        ),
    )
    bb2 = stk.BuildingBlock(
        smiles='[H]',
        functional_groups=(
            stk.SingleAtom(stk.H(0, charge=1))
            for k in range(2)
        ),
    )
    bb3 = stk.BuildingBlock(
        smiles='[Pt+2]',
        functional_groups=(
            stk.SingleAtom(stk.Pt(0, charge=2))
            for j in range(9)
        ),
    )

    molecule=Pt3_ClusterPosition(bb1, bb2, bb3)

    #Convert the molecule above into a BuildingBlock
    iron_oct_delta = stk.BuildingBlock.init_from_molecule(
        molecule=molecule,#Value returned by Pt3_ClusterPosition above
        functional_groups=[
            stk.SmartsFunctionalGroupFactory(
                smarts='[#78]~[#1]',
                bonders=(0,),
                deleters=(1,),
                # optimizer=stk.MCHammer(),
            ),
        ],
    )
    return iron_oct_delta

# Define the second part of the ligand
bb4 = stk.BuildingBlock(
    smiles=(
        #Benzyl + DIPP
        'N1C(C2C=C(N3C(=S)N(CC=C)C=C3)C=CC=2)=NC(C2C=C(N3C(=S)N(CC=C)C=C3)C=CC=2)=NC=1C1C=C(N2C(=S)N(CC=C)C=C2)C=CC=1'
    ),
    functional_groups=[
        stk.SmartsFunctionalGroupFactory(
            smarts='[#16]',
            bonders=(0,),
            deleters=(),
        ),
    ],
    # functional_groups=[stk.BromoFactory()],
)

# Tetrahedral cage
cage = stk.ConstructedMolecule(
    topology_graph=stk.cage.M4L4Tetrahedron(
        building_blocks={
            Pt3_Assembly(): (0, 1, 2, 3),
            bb4: (4, 5, 6, 7),
        },
        optimizer= stk.MCHammer(),
        # optimizer= stk.Collapser(),#The Collapser algorithm does not work well
    ),
)

stk.MolWriter().write(cage, r'F:\第一篇论文\三核金属簇建模\examplePt003.mol')