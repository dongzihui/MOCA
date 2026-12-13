# MOCA
* An intelligent agent that integrates a curated knowledge base (aka. <b>CageVault</b>), a predictive model (aka. <b>CageMind</b>) and an automated workstation (aka. <b>CageForge</b>) to elucidate design rules for large cages with controllable cavities. 
* This repository archives codes and model related to our work titled "<b>AI agent-assisted programmable design of large metal–organic cages with controllable internal cavities</b>"
## Project Structure
```
MOCA
│
├── CageMind
│   ├── build_moca_using_cagevault.py    # script of training CageMind model on MOCA/CageVault/CageVault.csv
│   ├── config.py                        # configuration file of build_moca_using_cagevault.py.
│   ├── Extra.csv                        # Extra test set (13 MOCs from Series I-III) 
│   ├── test_moca_on_extra.py            # Run extra test
│   ├── output
│   │   └── extra_inference
│   │       └── cagemind_model.joblib    # model trained on full MOCA/CageVault/CageVault.csv and tested on Extra.csv 
│   ├── WebApp
│   │   ├── app.py                       # Webpage of CageMind (CageMind as a web app)
│   │   └── static                       # Static resource for CageMind
│   └── stk_extended                     # code to extend current stk library
│       ├── Au_S_ClusterDong.py
│       ├── demo001.py
│       ├── demo002.mol
│       ├── DisplayModel.py
│       ├── DongCreate 
│       │   └── M2L3LanternDong.py 
│       ├── example1.mol
│       ├── example1.png
│       ├── example1.py 
│       ├── examplePt.mol
│       ├── metal_complex
│       │   └── trihedronDong
│       │       ├── __init__.py
│       │       ├── trihedronDong001.py
│       │       └── trihedronDong002.py
│       └── Pt3_ClusterDong.py
│
├── CageVault
│   ├── CageVault.csv       # Contact us for the complete dataset (1295 samples)   
│   ├── Density.py          # see Supplementary Methods 1 for more details
│   └── get_TDA_data.py     # see Supplementary Methods 1 for more details
├── README.md               # This file
└── requirements.txt        # External python packages to run this project
```  
## Quick Start
1. Python 3.12 is recommended and dependencies can be installed with
   > pip install -r requirements.txt
2. If <b><i>MOCA/CageVault/CageVault.csv</i></b> is the complete dataset (1295 samples), the model can be trained with 
   > python3 CageMind/build_moca_using_cagevault.py
3. Retrain the model on the complete dataset and then test the model on Extra.csv
   > python3 CageMind/test_moca_on_extra.py  
### Predict on new samples
- 1. Prepare Custom Topologies
  - 1.1 Place your topology definition files under <b><i>CageMind/stk_extended</i></b>.
  - 1.2 The assembly module can directly parse these custom topologies and metal cluster node templates.
- 2. Compute Descriptors & TDA Features
  - 2.1 Run pipelines inside <b><i>CageVault</i></b> to calculate Density descriptors and TDA topological features from input structures.
  - 2.2 Output: structured feature table and file(.mol) for modeling. 
- 3. Launch Web Service to do prediction
      ```
      cd website
      python app.py
      ```
- 4. Open the local web address in browser to use the interactive prediction interface. 


## Note
* Please contact us to request the complete dataset.

## Citation
* If this project is helpful for you research, please cite our work.
```

```

## Contact
```
Maintainer: Zihui Dong
Email: dongzihui@stumail.nwu.edu.cn
``` 

## License
MIT