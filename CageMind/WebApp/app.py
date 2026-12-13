# Development date: 2024/10/24


from flask import Flask, request, jsonify, send_from_directory, abort
from flask_cors import CORS
import yaml
import sys
import os
import importlib.util


# Read the geometry rules file
def ReadModelChooseYAML():
    config_file_path = r"D:\pycharm\projectFile\cageDemo001\website\static\ModelList.yml"
    # Read the file
    with open(config_file_path, "r", encoding="utf-8") as file:
        configData = yaml.safe_load(file)
        config = configData["GeometryModelNunmer"]
    return config

# Read the contents of the geometry rules file
def ReadModelChooseYAMLContent(config, ConfigContent):
    ConfigContent = config[ConfigContent] # ConfigContent is an array
    return ConfigContent

# # Interface for calling geometry-rule models
def AccordGeometryModelChoose(ConfigContent):
    config = ReadModelChooseYAML()
    GeometryModel = ReadModelChooseYAMLContent(config, ConfigContent)
    return GeometryModel

# # Interface for calling machine-learning model predictions
# Read the machine-learning model prediction file
def ReadMachineLearningModelChooseYAML():
    config_file_path = r"D:\pycharm\projectFile\cageDemo001\website\static\ModelList.yml"
    # Read the file
    with open(config_file_path, "r", encoding="utf-8") as file:
        configData = yaml.safe_load(file)
        config = configData["MachineLearningModelNunmer"]
    return config

# Read the contents of the machine-learning model prediction file
def ReadMachineLearningModelChooseYAMLContent(config, ConfigContent):
    ConfigMachineLearningContent = config[ConfigContent] # ConfigContent is an array
    return ConfigMachineLearningContent

# # Interface for calling machine-learning model predictions
def AccordMachineLearningModelChoose(ConfigContent):
    config = ReadMachineLearningModelChooseYAML()
    MachineLearningModel = ReadMachineLearningModelChooseYAMLContent(config, ConfigContent)
    return MachineLearningModel

# Connection interface for calling the model
def DisplayModelConnect():
    module_path20 = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'CustomTopology', 'Metal&Organic', 'DisplayModel.py'))
    module_dir20 = os.path.dirname(module_path20)
    if module_dir20 not in sys.path:
        sys.path.insert(0, module_dir20)
    module_name20 = os.path.splitext(os.path.basename(module_path20))[0]
    spec20 = importlib.util.spec_from_file_location(module_name20, module_path20)
    module20 = importlib.util.module_from_spec(spec20)
    sys.modules[module_name20] = module20
    spec20.loader.exec_module(module20)
    return module20

def AdaptModel(data):
    module_path11 = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'model', 'predict', 'BestModelPredict.py'))
    module_dir11 = os.path.dirname(module_path11)
    if module_dir11 not in sys.path:
        sys.path.insert(0, module_dir11)
    module_name11 = os.path.splitext(os.path.basename(module_path11))[0]
    spec11 = importlib.util.spec_from_file_location(module_name11, module_path11)
    module11 = importlib.util.module_from_spec(spec11)
    sys.modules[module_name11] = module11
    spec11.loader.exec_module(module11)
    data_pre = module11.BestModelPredict(data)
    return data_pre

# Look up the corresponding atomic number in the periodic table
def PeriodicAtomNumber(LigandConnectElement):
    element_atomic_number = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7,
    'O': 8, 'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14,
    'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21,
    'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28,
    'Cu': 29, 'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35,
    'Kr': 36, 'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42,
    'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49,
    'Sn': 50, 'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56,
    'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63,
    'Gd': 64, 'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70,
    'Lu': 71, 'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77,
    'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84,
    'At': 85, 'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90, 'Pa': 91,
    'U': 92, 'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98,
    'Es': 99, 'Fm': 100, 'Md': 101, 'No': 102, 'Lr': 103, 'Rf': 104,
    'Db': 105, 'Sg': 106, 'Bh': 107, 'Hs': 108, 'Mt': 109, 'Ds': 110,
    'Rg': 111, 'Cn': 112, 'Nh': 113, 'Fl': 114, 'Mc': 115, 'Lv': 116,
    'Ts': 117, 'Og': 118
    }
    element_value = element_atomic_number[LigandConnectElement]
    return element_value

def Data_Deal(result1, result2, result3, result4, result5, result6, result7, result8, result9):
    module_path11 = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'model', 'predict', 'RandomForestPre.py'))
    module_dir11 = os.path.dirname(module_path11)
    if module_dir11 not in sys.path:
        sys.path.insert(0, module_dir11)
    module_name11 = os.path.splitext(os.path.basename(module_path11))[0]
    spec11 = importlib.util.spec_from_file_location(module_name11, module_path11)
    module11 = importlib.util.module_from_spec(spec11)
    sys.modules[module_name11] = module11
    spec11.loader.exec_module(module11)
    data = [[result1, result2, result3, result4, result5, result6, result7, result8, result9]]
    data_pre = module11.RandomForestPre(data)
    return data_pre

# Convert the predicted index into the topology's proper name
def TopologicalNameConversion(TopologicalNumber):
    element_atomic_number = {
    '1': '1:Di2Di2', '2': '2:Di2Di2', '3': '3:Di2Di2', '4': '4:Di2Di2', '5': '5:Di3Di3', '6': '6:Di3Di3', '7': '7:Di3Di3',
    '8': '8:Di4Di4', '9': '9:Di4Di4', '10': '10:Di6Di6', '11': '11:Di6Di6', '12': '12:Di3Tri2', '13': '13:Di4Tet2', '14': '14:Di5Pen2',
    '15': '15:Di6Hex2', '16': '16:Tri2Di3', '17': '17:Tri4Tri4', '18': '18:Tri4Di6', '19': '19:Tet2Di4', '20': '20:Tet3Di6', '21': '21:Tet4Di8',
    '22': '22:Tet6Di12', '23': '23:Tri8Di4', '24': '24:Tri8Di12', '25': '25:Pen12Di24', '26': '26:Pen24Di48'
    }
    Topological = element_atomic_number[TopologicalNumber]
    return Topological

app = Flask(__name__)
CORS(app, origins="*")

@app.route('/', methods=['POST','GET'])
def submit_form():
    # Raw data
    print("==========原始数据==========")
    print(request.form)
    # Convert the raw data into a dict
    data = request.form.to_dict()
    # Convert the dict data into a list
    data = list(data.values())
    data = data[0]
    # Convert the list data into a string
    data = str(data)
    print("==========字符串数据==========")
    print(data)
    print("==========连接元素的最外层电子数==========")
    index1 = data.find("\r\n\r\n")
    index12 = data.find("\r\n------")
    result1 = data[len("\r\n\r\n")+index1:index12]
    print(result1)
    print("=========电荷密度=========")
    data = data[index1 + len("\r\n\r\n"):]
    index2 = data.find("\r\n\r\n")
    result2 = data[index2 + len("\r\n\r\n"):]
    index32 = result2.find("\r\n------")
    result2 = result2[:index32]
    print(result2)
    print("=========分子体积=========")
    data = data[index2 + len("\r\n\r\n"):]
    index3 = data.find("\r\n\r\n")
    result3 = data[index3 + len("\r\n\r\n"):]
    index42 = result3.find("\r\n------")
    result3 = result3[:index42]
    print(result3)
    print("=========温度K=========")
    data = data[index3 + len("\r\n\r\n"):]
    index4 = data.find("\r\n\r\n")
    result4 = data[index4 + len("\r\n\r\n"):]
    index52 = result4.find("\r\n------")
    result4 = result4[:index52]
    print(result4)
    print("=========配体配位数=========")
    data = data[index4 + len("\r\n\r\n"):]
    index5 = data.find("\r\n\r\n")
    result5 = data[index5 + len("\r\n\r\n"):]
    index62 = result5.find("\r\n------")
    result5 = result5[:index62]
    print(result5)
    print("=========节点配位数=========")
    data = data[index5 + len("\r\n\r\n"):]
    index6 = data.find("\r\n\r\n")
    result6 = data[index6 + len("\r\n\r\n"):]
    index72 = result6.find("\r\n------")
    result6 = result6[:index72]
    print(result6)
    print("=========同调群个数=========")
    data = data[index6 + len("\r\n\r\n"):]
    index7 = data.find("\r\n\r\n")
    result7 = data[index7 + len("\r\n\r\n"):]
    index82 = result7.find("\r\n------")
    result7 = result7[:index82]
    print(result7)
    print("=========平均持续时间=========")
    data = data[index7 + len("\r\n\r\n"):]
    index8 = data.find("\r\n\r\n")
    result8 = data[index8 + len("\r\n\r\n"):]
    index102 = result8.find("\r\n------")
    result8 = result8[:index102]
    print(result8)
    print("=========最大持续时间=========")
    data = data[index8 + len("\r\n\r\n"):]
    index9 = data.find("\r\n\r\n")
    result9 = data[index9 + len("\r\n\r\n"):]
    index112 = result9.find("\r\n------")
    result9 = result9[:index112]
    print(result9)
    print("==========配体 smiles(LS)==========")
    data = data[index9 + len("\r\n\r\n"):]
    index10 = data.find("\r\n\r\n")
    result10 = data[index10 + len("\r\n\r\n"):]
    index132 = result10.find("\r\n------")
    result10 = result10[:index132]
    print(result10)
    print("==========配体连接位点(LBS)==========[S]")
    data = data[index10 + len("\r\n\r\n"):]
    index11 = data.find("\r\n\r\n")
    result11 = data[index11 + len("\r\n\r\n"):]
    index142 = result11.find("\r\n------")
    result11 = result11[:index142]
    result11 = result11[1:-1]
    result11 = PeriodicAtomNumber(result11)
    print(result11)
    print("==========Node smiles(NS)==========[Cu+2]")
    data = data[index11 + len("\r\n\r\n"):]
    index12 = data.find("\r\n\r\n")
    result12 = data[index12 + len("\r\n\r\n"):]
    index152 = result12.find("\r\n------")
    result12 = result12[:index152]
    result1501 = result12[0:3]
    result1502 = result12[4:]
    result12 = result1501+'+'+result1502
    print(result12)

    # Classify the data with the appropriate prediction model; the data is fabricated and must be changed here ============
    data_pre = Data_Deal(result1, result2, result3, result4, result5, result6, result7, result8,  result9)
    data_pre = data_pre[0]
    # Interaction between the prediction model and the topology model, producing a downloadable file
    module20 = DisplayModelConnect()
    #Atomic number of the element connecting the ligand
    element_value = str(result11)
    settle_element_value = '[#' + element_value + ']'
    # Assembled structure display ====
    LigandSmiles = str(result10)
    NodeSmiles = str(result12)
    print("########################")


    module20.DisplayModel(data_pre, LigandSmiles, NodeSmiles, settle_element_value)
    data_pre = str(data_pre)
    data_pre = TopologicalNameConversion(data_pre)
    # # Return the response
    response = {
        'status': 'success',
        'data': {
            'MachineLearningModel': data_pre
        }
    }
    return jsonify(response)
# Set the file storage directory
FILE_DIRECTORY = r'D:\pycharm\projectFile\cageDemo001\website\static\file'
@app.route('/download/<filename>', methods=['GET', 'POST'])
def download_file(filename):
    # Ensure the filename is safe, avoiding security issues such as directory traversal attacks
    # This is only a simple example; real applications should perform stricter validation
    if not filename.replace('.', '', 1).isalnum():  # Simple filename validation: only letters, digits, and a single dot (for the file extension) are allowed
        abort(400, description="Invalid filename")

    file_path = os.path.join(FILE_DIRECTORY, filename)

    # Check whether the file exists
    if not os.path.isfile(file_path):
        abort(404, description="File not found")

    # Send the file
    try:
        return send_from_directory(FILE_DIRECTORY, filename, as_attachment=True)
    except Exception as e:
        abort(500, description=f"Error sending file: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
