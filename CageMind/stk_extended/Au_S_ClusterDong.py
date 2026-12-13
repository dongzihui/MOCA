# Development date: 2024/9/18


import numpy as np
import stk
from rdkit import Chem
from rdkit.Chem import Draw 


#Redefine the vertex
class Au_S_ClusterVertex(stk.Vertex):
    def __init__(self, id, position):
        super().__init__(id, position)

    def clone(self):
        return Au_S_ClusterVertex(self.get_id(), self.get_position())

    def place_building_block(self, building_block, edges):
        return self._position + np.zeros((building_block.get_num_atoms(), 3))

    def map_functional_groups_to_edges(self, building_block, edges):
        fg_ids = range(building_block.get_num_functional_groups())
        return {fg_id: edge.get_id() for fg_id, edge in zip(fg_ids, edges)}

#Redefine the edge
class Au_S_ClusterEdge(stk.Edge):
    def __init__(self, id, vertex1, vertex2):
        super().__init__(id, vertex1, vertex2)
        self._vertex1 = vertex1
        self._vertex2 = vertex2

    def clone(self):
        return Au_S_ClusterEdge(
            self.get_id(),
            self.get_vertex1().clone(),
            self.get_vertex2().clone()
        )

    def get_vertex1(self):
        return self._vertex1

    def get_vertex2(self):
        return self._vertex2

#Redefine a topology graph built from vertices and edges
class Au_S_ClusterTopologyGraph(stk.TopologyGraph):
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
        return Au_S_ClusterTopologyGraph(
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
#Define the positions of sulfur and gold
positions = [
    (0, 0, 2),#Position of the single sulfur atom
    (1, 1.46,0),
    (-1.74, 0,0),
    ( 1, -1.46,0)
]
#Position the vertices and edges (gold and sulfur positions) as a tetrahedral structure
#Input: two BuildingBlocks; output: a molecule
def Au_S_ClusterPosition(bb1, bb2):
    vertices = [Au_S_ClusterVertex(i, positions[i]) for i in range(4)]
    edges = [Au_S_ClusterEdge(0, vertices[0], vertices[1]),
             Au_S_ClusterEdge(1, vertices[0], vertices[2]),
             Au_S_ClusterEdge(2, vertices[0], vertices[3]),
             Au_S_ClusterEdge(3, vertices[1], vertices[2]),
             Au_S_ClusterEdge(4, vertices[2], vertices[3]),
             Au_S_ClusterEdge(5, vertices[3], vertices[1])]

    tg = Au_S_ClusterTopologyGraph(
        building_block_vertices={
            bb2: [vertices[i] for i in range(1, 4)],  # Three gold atoms
            # bb1: [vertices[i] for i in range(0)]
            bb1: [vertices[0]]  # Sulfur on the cluster
        },
        edges=edges
    )
    # Build the molecule
    molecule = stk.ConstructedMolecule(tg)
    return molecule


#Instantiate
# Create two BuildingBlock instances.
bb1 = stk.BuildingBlock(
    smiles='[S+2]',
    functional_groups=(
        stk.SingleAtom(stk.S(0, charge=3))
        for i in range(3)
    ),
)
bb2 = stk.BuildingBlock(
    smiles='[Au+2]',
    functional_groups=(
        stk.SingleAtom(stk.Au(0, charge=3))
        for i in range(4)
    ),
)

molecule = Au_S_ClusterPosition(bb1, bb2)
#Convert the molecule above into a BuildingBlock
iron_oct_delta = stk.BuildingBlock.init_from_molecule(
            molecule=molecule,#Value returned by Au_S_ClusterPosition above
            functional_groups=[
                stk.SmartsFunctionalGroupFactory(
                    smarts='[#79]~[#16]',
                    bonders=(0,),
                    deleters=(),
                ),
            ],
        )
#
# ## Define the second part of the ligand; the attachment point is Br
bb3 = stk.BuildingBlock(
    smiles=(
        #Benzyl + DIPP
        'C1CN(C2C(C(C)C)=CC=CC=2C(C)C)C(Br)N1CC1=CC=C(CN2C(Br)'
        # 'N(C3C(C(C)C)=CC=CC=3C(C)C)C=C2)C=C1'
    ),
    functional_groups=[stk.BromoFactory()],
)
#Assemble them together
cage = stk.ConstructedMolecule(
    topology_graph=stk.cage.M4L6TetrahedronSpacer(
        building_blocks={
            iron_oct_delta: (0, 1, 2, 3),
            bb3: (4, 5, 6, 7, 8, 9),
        },
        # optimizer=stk.MCHammer(),
        optimizer=stk.Collapser(),
    ),
)

# Write the mol file
stk.MolWriter().write(cage, 'cage060.mol')
# Convert the mol file into an RDKit molecule
mol = Chem.MolFromMolFile('cage060.mol')
# Generate a 2D image from the molecule
Draw.MolToFile(mol,"cage060.png")


# Visualization using JupyterLab
# def visualize_molecule_2d(molecule):
#     # Convert to an RDKit molecule object
#     rdkit_mol = molecule.to_rdkit_mol()
#     # Visualize
#     img = Draw.MolToImage(rdkit_mol, size=(300, 300))
#     display(img)  # Display the image with IPython
#
#
# def visualize_molecule_3d(molecule):
#     # Convert to an RDKit molecule object
#     rdkit_mol = molecule.to_rdkit_mol()
#     # Add hydrogens with RDKit
#     rdkit_mol = Chem.AddHs(rdkit_mol)
#
#     # Get the molecular coordinates
#     mol_block = Chem.MolToMolBlock(rdkit_mol)
#     # 3D visualization with py3Dmol
#     viewer = py3Dmol.view(width=800, height=600)
#     viewer.addModel(mol_block, "mol")
#     viewer.setStyle({"stick": {}})
#     viewer.zoomTo()
#     viewer.show()
#
# visualize_molecule_2d(molecule)
# visualize_molecule_3d(molecule)