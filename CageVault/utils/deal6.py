# This method obtains the adjacency matrix of a molecule
# Input: a mol object converted from SMILES
from rdkit import Chem
import numpy as np

def get_adjacency_matrix(mol):
    # Get the number of atoms in the molecule
    num_atoms = mol.GetNumAtoms()

    # Initialize a num_atoms x num_atoms zero matrix
    adj_matrix = np.zeros((num_atoms, num_atoms), dtype=int)

    # Iterate over the bonds in the molecule
    for bond in mol.GetBonds():
        # Get the indices of the two atoms connected by the bond
        start_atom_idx = bond.GetBeginAtomIdx()
        end_atom_idx = bond.GetEndAtomIdx()

        # Mark these two atoms as connected in the adjacency matrix
        adj_matrix[start_atom_idx, end_atom_idx] = 1
        adj_matrix[end_atom_idx, start_atom_idx] = 1  # Required for an undirected graph

    return adj_matrix


# Example: load a molecule from a SMILES string
# smiles = 'C1=CC=CC=C1'  # SMILES representation of benzene
# mol = Chem.MolFromSmiles(smiles)
#
# # Obtain the adjacency matrix
# adj_matrix = get_adjacency_matrix(mol)
#
# # Print the adjacency matrix
# print(adj_matrix)