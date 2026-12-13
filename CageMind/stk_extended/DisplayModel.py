# Development date: 2024/11/6


import sys
import os
import importlib.util

def ConnectExample(example1Name):
    module_path21 = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'Metal&Organic', example1Name))
    module_dir21 = os.path.dirname(module_path21)
    if module_dir21 not in sys.path:
        sys.path.insert(0, module_dir21)
    module_name21 = os.path.splitext(os.path.basename(module_path21))[0]
    spec21 = importlib.util.spec_from_file_location(module_name21, module_path21)
    module21 = importlib.util.module_from_spec(spec21)
    sys.modules[module_name21] = module21
    spec21.loader.exec_module(module21)
    return module21


# ModelNumber: predicted model class; LigandSmiles: ligand SMILES;
# NodeSmiles: node SMILES;
# Interface for calling the model
def DisplayModel(ModelNumber, LigandSmiles, NodeSmiles, settle_element_value):
    dictionary = {1: 'example1.py', 2: 'example2.py', 3: 'example3.py', 4: 'example4.py', 5: 'example5.py',
                  6: 'example6.py', 7: 'example7.py', 8: 'example8.py', 9: 'example9.py', 10: 'example10.py',
                  11: 'example11.py', 12: 'example12.py', 13: 'example13.py', 14: 'example14.py', 15: 'example15.py',
                  16: 'example16.py', 17: 'example17.py', 18: 'example18.py', 19: 'example19.py', 20: 'example20.py',
                  21: 'example21.py', 22: 'example22.py', 23: 'example23.py', 24: 'example24.py', 25: 'example25.py',
                  26: 'example26.py'
                  }  # dictionary
    exampleName = dictionary[ModelNumber]
    module21 = ConnectExample(exampleName)
    module21.example(LigandSmiles, NodeSmiles, settle_element_value)
    print(exampleName+'调用成功！')


# An example
# ModelNumber = 25
# LigandSmiles = 'C1C(C2C=CC(Br)=CC=2)=CC=C(C2C=CC(Br)=CC=2)C=1'
# NodeSmiles = '[Cu+4]'
# settle_element_value = '[#35]~[#6]'
# DisplayModel(ModelNumber, LigandSmiles, NodeSmiles, settle_element_value)



