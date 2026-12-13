# Development date: 2024/9/20


import stk
from rdkit import Chem
from rdkit.Chem import Draw


def example(LigandSmiles, NodeSmiles, settle_element_value):
    bb1 = stk.BuildingBlock(
        # smiles='[Pd+2]',
        smiles=NodeSmiles,
        functional_groups=(
            stk.SingleAtom(stk.Pd(0, charge=2))
                for i in range(2)
            ),
        position_matrix=[[0, 0, 0]],
    )

    bb2 = stk.BuildingBlock(
        smiles=(
            # 'C1C=CC(Br)=C(Br)C=1'
            LigandSmiles
        ),
        functional_groups=[
            stk.SmartsFunctionalGroupFactory(
                smarts=settle_element_value,
                bonders=(0,),
                deleters=(),
            ),
        ],
    )

    cage = stk.ConstructedMolecule(
        topology_graph=stk.cage.M2L2_squareDong003(
            corners=bb1,
            linkers=bb2,
            # optimizer=stk.Collapser(),
            # optimizer=stk.MCHammer(),
        ),
    )

    # Write the mol file
    stk.MolWriter().write(cage, r'D:\pycharm\projectFile\cageDemo001\website\static\file\example.mol')
    # Convert the mol file into an RDKit molecule
    # mol = Chem.MolFromMolFile('example1.mol')
    # # Generate a 2D image from the molecule
    # Draw.MolToFile(mol,"example1.png")

# An example
# LigandSmiles = 'COC1C(C2C=CN=CC=2)=CC=CC=1C1C(OC)=C(C2C=CN=CC=2)C=CC=1'
# NodeSmiles = '[Co+2]'
# settle_element_value = '[#7]'
# example(LigandSmiles, NodeSmiles, settle_element_value)
