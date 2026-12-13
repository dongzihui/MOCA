"""Models, prespecified search spaces, and experiment constants.

Constants here are the single source of truth: build_moca_using_cagevault.py,
make_figure.py and test_moca_on_extra.py read them directly and expose no flag to
change them, so a run is fully described by the code revision it was launched from.
"""

from pathlib import Path

from sklearn.svm         import SVC
from sklearn.tree        import DecisionTreeClassifier
from sklearn.ensemble    import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from catboost            import CatBoostClassifier
from xgboost             import XGBClassifier

DATA_PATH = Path(__file__).resolve().parent.parent / "CageVault" / "CageVault.csv"

# One merged, prespecified grid per algorithm. Forest tree counts are a
# variance-reduction knob rather than a capacity knob, so a deep tree-count grid
# cannot overfit and no candidate here is chosen on test-set evidence.

MODELS1 = {
    "RandomForest": (
        RandomForestClassifier(random_state=42, n_jobs=1),
        {
            "model__n_estimators": [200], 
            "model__max_depth": [None],
            "model__min_samples_split": [2],
        },
    ),
}
MODELS = {
    "RandomForest": (
        RandomForestClassifier(random_state=42, n_jobs=1),
        {
            "model__n_estimators": [200, 400, 800, 1600],  
            "model__max_depth": [None, 8, 10, 12, 14], 
            "model__min_samples_split": [2, 5, 10], 
        },
    ),
    "CatBoost": (
        CatBoostClassifier(
            random_seed=42, verbose=False, allow_writing_files=False, thread_count=1
        ),
        {
            "model__iterations": [200, 400, 800],
            "model__depth": [4, 6, 8],
            "model__learning_rate": [0.01, 0.03, 0.1],
        },
    ),
    "DecisionTree": (
        DecisionTreeClassifier(random_state=42),
        {
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
        },
    ),
    "SVM": (
        SVC(random_state=42, probability=True),
        {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__gamma": ["scale", 0.001, 0.01, 0.1],
        },
    ),
    "NaiveBayes": (
        GaussianNB(),
        {},
    ),
    "XGBoost": (
        XGBClassifier(
            random_state=42,
            eval_metric="mlogloss",
            n_jobs=1,
        ),
        {
            "model__n_estimators": [200, 400, 800],
            "model__max_depth": [2, 3, 5],
            "model__learning_rate": [0.03, 0.1, 0.2],
            "model__subsample": [0.6, 0.8, 1.0],
        },
    ),
}

SCALE_MODELS = {"SVM", "NaiveBayes"}
NESTED_OUTER_CV = 4
NESTED_INNER_CV = 5
SPLIT_RATIO = 0.20
RANDOM_STATE = 42
CV_SEEDS = (42, 137, 2026)
SEARCH_JOBS = 80
RARE_THRESHOLD = 0.02

# The scorer the inner grid search maximizes. Macro-F1 rather than accuracy
# because the retained classes run from about 620 rows to about 28, and accuracy
# gives a class 48 times the weight of another: a candidate that buys accuracy by
# funnelling a small class into its larger neighbour scores better on accuracy
# and worse on every metric the paper reports. Macro-F1 gives each class equal
# weight, which is the quantity the Results section leads with.
SELECTION_METRIC = "f1_macro"

# Bootstrap resamples for the confidence intervals on the pooled nested-CV
# metrics. Each resample draws the pooled out-of-fold rows from one seed,
# stratified by true class so every class keeps its support, and recomputes the
# whole metric set. 2000 puts the 2.5th percentile's own sampling error below the
# third decimal, which is the last digit the tables report.
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 42

FEATURES            = ("NVEDA", "ED", "MV", "T", "LT", "NC", "NHG", "AD", "MD")
COUNT_FEATURES      = ("NVEDA", "LT", "NC", "NHG")
CONTINUOUS_FEATURES = ("ED", "MV", "T", "AD", "MD")
TOPOLOGICAL_GRAPH   = {
 0 : r'$ \mathrm{Other}                        \ ( \mathbf{0 } ) $',
 1 : r'$ \mathrm{Di } ^{2}  \mathrm{Di } ^{2}  \ ( \mathbf{1 } ) $',
 2 : r'$ \mathrm{Di } ^{2}  \mathrm{Di } ^{2}  \ ( \mathbf{2 } ) $',
 3 : r'$ \mathrm{Di } ^{2}  \mathrm{Di } ^{2}  \ ( \mathbf{3 } ) $',
 4 : r'$ \mathrm{Di } ^{2}  \mathrm{Di } ^{2}  \ ( \mathbf{4 } ) $',
 5 : r'$ \mathrm{Di } ^{3}  \mathrm{Di } ^{3}  \ ( \mathbf{5 } ) $',
 6 : r'$ \mathrm{Di } ^{3}  \mathrm{Di } ^{3}  \ ( \mathbf{6 } ) $',
 7 : r'$ \mathrm{Di } ^{3}  \mathrm{Di } ^{3}  \ ( \mathbf{7 } ) $',
 8 : r'$ \mathrm{Di } ^{4}  \mathrm{Di } ^{4}  \ ( \mathbf{8 } ) $',
 9 : r'$ \mathrm{Di } ^{4}  \mathrm{Di } ^{4}  \ ( \mathbf{9 } ) $',
 10: r'$ \mathrm{Di } ^{6}  \mathrm{Di } ^{6}  \ ( \mathbf{10} ) $',
 11: r'$ \mathrm{Di } ^{6}  \mathrm{Di } ^{6}  \ ( \mathbf{11} ) $',
 12: r'$ \mathrm{Di } ^{3}  \mathrm{Tri} ^{2}  \ ( \mathbf{12} ) $',
 13: r'$ \mathrm{Di } ^{4}  \mathrm{Tet} ^{2}  \ ( \mathbf{13} ) $',
 14: r'$ \mathrm{Di } ^{5}  \mathrm{Pen} ^{2}  \ ( \mathbf{14} ) $',
 15: r'$ \mathrm{Di } ^{6}  \mathrm{Hex} ^{2}  \ ( \mathbf{15} ) $',
 16: r'$ \mathrm{Tri} ^{2}  \mathrm{Di } ^{3}  \ ( \mathbf{16} ) $',
 17: r'$ \mathrm{Tri} ^{4}  \mathrm{Tri} ^{4}  \ ( \mathbf{17} ) $',
 18: r'$ \mathrm{Tri} ^{4}  \mathrm{Di } ^{6}  \ ( \mathbf{18} ) $',
 19: r'$ \mathrm{Tet} ^{2}  \mathrm{Di } ^{4}  \ ( \mathbf{19} ) $',
 20: r'$ \mathrm{Tet} ^{3}  \mathrm{Di } ^{6}  \ ( \mathbf{20} ) $',
 21: r'$ \mathrm{Tet} ^{4}  \mathrm{Di } ^{8}  \ ( \mathbf{21} ) $',
 22: r'$ \mathrm{Tet} ^{6}  \mathrm{Di } ^{12} \ ( \mathbf{22} ) $',
 23: r'$ \mathrm{Tri} ^{8}  \mathrm{Di } ^{6}  \ ( \mathbf{23} ) $',
 24: r'$ \mathrm{Tri} ^{8}  \mathrm{Di } ^{12} \ ( \mathbf{24} ) $',
 25: r'$ \mathrm{Pen} ^{12} \mathrm{Di } ^{24} \ ( \mathbf{25} ) $',
 26: r'$ \mathrm{Pen} ^{24} \mathrm{Di } ^{48} \ ( \mathbf{26} ) $'
} 
