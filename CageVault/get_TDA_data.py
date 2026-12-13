from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from utils.deal6 import get_adjacency_matrix
from utils.deal7 import calculate_centroid, translate_to_origin
from utils.deal2 import euclidean_distance
from utils.deal8 import getAtomAnalysisInfo, getAfterPCAInfo
from utils.deal10 import TDA_Analyse, ThreeD_PCA_2D

### Input: SMILES string
### Generate one 3D conformation
### Optimize the conformation with the MMFF force field
### Display the conformation image
### Generate 3D coordinates of the atoms in the molecule
### Compute the molecular centroid and translate the graph so the centroid is at the origin (deal7)
#### Output the xyz coordinates of the translated graph as 1D arrays
#### Adjacency-euclidean distance matrix (deal6, deal2)
#### Obtain the atomic numbers of the atoms ordered by atom index as an array
#### Integrate the vector data and unify the length (deal8)

def getTDA(smiles):
    # Generate a molecule from the SMILES string
    mol = Chem.MolFromSmiles(smiles)
    AllChem.EmbedMultipleConfs(mol, numConfs=1)

    # Make sure the molecule is valid
    if not mol:
        raise ValueError("Invalid SMILES string")

    # Add explicit hydrogen atoms to the molecule
    mol = Chem.AddHs(mol)

    # Generate a 3D conformation of the molecule
    AllChem.EmbedMolecule(mol, useRandomCoords=True)

    # Optimize the conformation with the MMFF force field
    success = AllChem.MMFFOptimizeMoleculeConfs(mol)
    # print(success)

    ## Show this conformation
    # Write out the mol file
    molblock = Chem.MolToMolBlock(mol)
    print(molblock,file=open('example1.mol','w+'))
    # Read the mol file back in
    mol = Chem.MolFromMolFile('example1.mol')
    # # Generate a 2D image after reading it back
    Draw.MolToFile(mol,"example1.png")

    # Check whether the optimization succeeded
    if success:
        # Get the coordinates of the molecule
        coords = mol.GetConformers()[0].GetPositions()
        # Get the atoms of the molecule
        atoms = list(mol.GetAtoms())
        # fig = plt.figure(figsize=(6, 4))
        # ax = fig.add_subplot(projection='3d')
        coordslist =[]
        atomic_num_arr = []
        # Print the atom coordinates including the atom index
        # print('Original coordinates and atom indices')
        coordslist_arrs = []
        for i, (x, y, z) in enumerate(coords):
            atom = atoms[i - 1]
            # Get the atom index id
            atomic_num = atom.GetIdx()
            # Get the atomic number
            atomic_chemnum = atom.GetAtomicNum()
            # print(f"Atom {i}: x={x:.3f}, y={y:.3f}, z={z:.3f}, atomic_num={atomic_num:.0f}, atomic_chemnum={atomic_chemnum:.0f}")
            # ax.scatter(x, y, z, c='b', marker='o')
            # ax.text(x, y, z, f'({x}, {y}, {z})')
            coordslist.append([x, y, z, atomic_num, atomic_chemnum])
            atomic_num_arr.append(atomic_num)
        # Set the axis labels
        # ax.set_xlabel('X Label')
        # ax.set_ylabel('Y Label')
        # ax.set_zlabel('Z Label')
        # # Set the title
        # ax.set_title('3D Scatter Plot')
        # # ax.view_init(elev=20., azim=90)
        # # Show the figure
        # plt.savefig("mygraph.png")
    else:
        print("UFF optimization failed")
    # Select the largest atom index value
    max_value = max(atomic_num_arr)
    # Sort by atom id to obtain arrays
    x2 = []
    y2 = []
    z2 = []
    T = 0
    # Order the coordinates by atom index (there are no index gaps)
    coordslist_id = []
    atomic_chemnum_list = []
    for n1 in range(max_value+1):# Order of the new arrays
        for n2 in range(len(coordslist)):
            n3 = coordslist[n2][3]
            # Build the xyz coordinate arrays by atom index id
            if coordslist[n2][3] == n1:
                x2.append(coordslist[n2][0])
                y2.append(coordslist[n2][1])
                z2.append(coordslist[n2][2])
                T = 1
                coordslist_id.append(coordslist[n1][0:3])
                # Build the atomic-number array by atom index id
                atomic_chemnum_list.append(coordslist[n2][4])
        if T != 1:
            x2.append(0)
            y2.append(0)
            z2.append(0)
    # Get the adjacency matrix of the molecule
    # Obtain the adjacency matrix
    adj_matrix = get_adjacency_matrix(mol)
    # print(adj_matrix)
    # Print the adjacency matrix
    coordslist=np.array(coordslist)
    # Compute the centroid
    centroid = calculate_centroid(coordslist_id)
    # print(f"Centroid coordinates: {centroid}")
    # Translate the graph to the origin
    translated_vertices = translate_to_origin(coordslist_id, centroid)
    # print(f"Translated vertex coordinates:\n{translated_vertices}")
    x3 = []
    y3 = []
    z3 = []
    for n4 in range(len(translated_vertices)):
        x3.append(translated_vertices[n4][0])
        y3.append(translated_vertices[n4][1])
        z3.append(translated_vertices[n4][2])
        
    adj_matrix_distance = np.zeros((max_value+1, max_value+1), dtype=float)
    for j in range(len(adj_matrix)):
        for k in range(j + 1, len(adj_matrix)):
            if adj_matrix[j, k] == 1:
                point1 = translated_vertices[j]
                point2 = translated_vertices[k]
                distance = euclidean_distance(point1, point2)
                adj_matrix_distance[j,k] = distance
                adj_matrix_distance[k,j] = distance
                # print(adj_matrix_distance[k,j]) 

    # Get the atomic numbers ordered by atom index as an array
    A = np.array(atomic_chemnum_list) 
    # Integrate the vector data and unify the length
    x3 = np.array([x3])
    y3 = np.array([y3])
    z3 = np.array([z3])
    atomic_chemnum_list = np.array([atomic_chemnum_list]) 
    fristData = getAtomAnalysisInfo(x3,y3,z3, adj_matrix_distance, atomic_chemnum_list)
    # Reduce the dimensionality of the processed data and display it in a 2D Cartesian coordinate system
    getAfterPCAInfo(fristData) 
    translated_vertices = np.array(translated_vertices, dtype=float) 
    TWOD = ThreeD_PCA_2D(translated_vertices)
    TDA_result = []
    TDA_result = TDA_Analyse(TWOD)
    return TDA_result 

# Example
# Define a SMILES string as the entry point
smiles = 'C1C(CC2C(=[Se])C(C3C=CC=CC=3C(C)C)C=C2)=CC=C(CC2C(=[Se])C(C3C=CC=CC=3C(C)C)C=C2)C=1'
number_of_homology_groups, _, average_duration, maximum_duration, _ = getTDA(smiles)