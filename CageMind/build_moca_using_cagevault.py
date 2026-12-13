import hashlib, json, math, time, joblib, numpy as np, pandas as pd, shutil, warnings
from pathlib import Path
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import (
    CONTINUOUS_FEATURES,
    COUNT_FEATURES,
    CV_SEEDS,
    DATA_PATH,
    FEATURES,
    MODELS,
    NESTED_INNER_CV,
    NESTED_OUTER_CV,
    RANDOM_STATE,
    RARE_THRESHOLD,
    SCALE_MODELS,
    SEARCH_JOBS,
    SELECTION_METRIC,
    SPLIT_RATIO,
)

OUT = Path(__file__).resolve().parent / "output"
CACHE = OUT / "cache"

OVERALL_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_F1",
    "MCC",
    "macro_AUC_OVR",
)

PER_CLASS_METRICS = (
    "f1-score",
    "precision",
    "recall",
    "support",
)

SELECTION_COLUMN = {"f1_macro": "macro_F1"}

# The two do-nothing strategies the baseline is reported for. They are not two
# spellings of one number: on macro-F1 they disagree about which is the steeper
# floor, and which one wins depends on the metric -- see write_baseline.
DUMMY_STRATEGIES = ("most_frequent", "stratified")


def metrics_from_arrays(labels, predictions, probabilities, class_labels):
    labels = np.asarray(labels).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    class_labels = np.asarray(class_labels).reshape(-1)
    values = {
        "accuracy"        : float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_precision" : float(precision_score(labels, predictions, labels=class_labels,
                                                  average="macro", zero_division=0)),
        "macro_recall"    : float(recall_score(labels, predictions, labels=class_labels,
                                               average="macro", zero_division=0)),
        "macro_F1"        : float(f1_score(labels, predictions, labels=class_labels,
                                           average="macro", zero_division=0)),
        "MCC"             : float(matthews_corrcoef(labels, predictions)),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        if len(class_labels) == 2:
            values["macro_AUC_OVR"] = float(
                roc_auc_score(labels == class_labels[1], probabilities[:, 1])
            )
        else:
            values["macro_AUC_OVR"] = float(
                roc_auc_score(labels, probabilities, labels=class_labels,
                              average="macro", multi_class="ovr")
            )
    return values


def derive_class_metrics(matrix, row):
    matrix = np.asarray(matrix, dtype=float)
    totals = matrix.sum()
    true_positive = float(matrix[row, row])
    false_negative = float(matrix[row, :].sum() - true_positive)
    false_positive = float(matrix[:, row].sum() - true_positive)
    true_negative = float(totals - true_positive - false_negative - false_positive)
    support = true_positive + false_negative
    if support == 0:
        raise ValueError(f"Class at row {row} has no rows in the pool.")
    recalled = true_positive / support
    specific = (true_negative / (true_negative + false_positive)
                if (true_negative + false_positive) else 0.0)
    denominator = math.sqrt(
        (true_positive + false_positive) * (true_positive + false_negative)
        * (true_negative + false_positive) * (true_negative + false_negative)
    )
    expected = (((true_positive + false_negative) * (true_positive + false_positive)
                 + (false_positive + true_negative) * (false_negative + true_negative))
                / totals ** 2)
    observed = (true_positive + true_negative) / totals
    return {
        "precision": (true_positive / (true_positive + false_positive)
                      if (true_positive + false_positive) else 0.0),
        "recall": recalled,
        "f1-score": (2 * true_positive / (2 * true_positive + false_positive + false_negative)
                     if (2 * true_positive + false_positive + false_negative) else 0.0),
        "accuracy": (true_positive + true_negative) / totals,
        "specificity": specific,
        "balanced_accuracy": (recalled + specific) / 2.0,
        "MCC": ((true_positive * true_negative - false_positive * false_negative)
                / denominator if denominator else 0.0),
        "kappa": ((observed - expected) / (1 - expected) if expected != 1 else 0.0),
        "support": int(support),
    }


def per_class_rows(frame, class_labels):
    labels = np.asarray(frame["actual"]).reshape(-1)
    predictions = np.asarray(frame["predicted"]).reshape(-1)
    class_labels = np.asarray(class_labels)
    matrix = confusion_matrix(labels, predictions, labels=class_labels)
    return [
        {"label": int(label), **{
            metric: value for metric, value in derive_class_metrics(matrix, row).items()
            if metric in PER_CLASS_METRICS
        }}
        for row, label in enumerate(class_labels)
    ]


def overall_metrics_of(frame, class_labels):
    probability_columns = [f"probability_{int(label)}" for label in class_labels]
    return metrics_from_arrays(
        np.asarray(frame["actual"]).reshape(-1),
        np.asarray(frame["predicted"]).reshape(-1),
        frame[probability_columns].to_numpy(dtype=float),
        np.asarray(class_labels),
    )


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default,
                   allow_nan=False),
        encoding="utf-8",
    )


class ClassWeightedClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, features, labels):
        self.estimator_ = clone(self.estimator)
        weights = compute_sample_weight("balanced", labels)
        self.estimator_.fit(features, labels, sample_weight=weights)
        self.classes_ = np.asarray(self.estimator_.classes_)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, features):
        check_is_fitted(self)
        return np.asarray(self.estimator_.predict(features)).reshape(-1)

    def predict_proba(self, features):
        check_is_fitted(self)
        return self.estimator_.predict_proba(features)


def build_pipeline(name, seed):
    estimator = clone(MODELS[name][0])
    parameters = estimator.get_params()
    seed_parameter = "random_seed" if name == "CatBoost" else "random_state"
    if seed_parameter in parameters:
        estimator.set_params(**{seed_parameter: seed})
    steps = []
    if name in SCALE_MODELS:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", ClassWeightedClassifier(estimator)))
    return Pipeline(steps)


def search_space(name):
    return {
        key.replace("model__", "model__estimator__", 1): values
        for key, values in MODELS[name][1].items()
    }


def best_index(results):
    means = np.asarray(results["mean_test_score"])
    if not np.isfinite(means).all():
        raise ValueError("Search produced a nonfinite score.")
    return int(np.argmax(means))


def validate_data(data):
    if set(COUNT_FEATURES) & set(CONTINUOUS_FEATURES):
        raise ValueError("Feature roles must be disjoint.")
    if set(COUNT_FEATURES) | set(CONTINUOUS_FEATURES) != set(FEATURES):
        raise ValueError("Every feature must have a declared role.")
    if not set(FEATURES + ("Label",)).issubset(data.columns):
        raise ValueError("Required feature or Label columns are missing.")
    if not np.isfinite(data[list(FEATURES) + ["Label"]].to_numpy(dtype=float)).all():
        raise ValueError("Missing or nonfinite values are not supported.")
    for feature in COUNT_FEATURES + ("Label",):
        values = data[feature].to_numpy()
        if np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError(f"Expected nonnegative integers in {feature}.")


def prepare_labeled_data(data):
    counts = data["Label"].value_counts()
    rare = sorted(int(label) for label, count in counts.items()
                  if label != 0 and count / len(data) < RARE_THRESHOLD)
    labeled = data[~data["Label"].isin(rare)].copy()
    mapping = {int(label): index
               for index, label in enumerate(sorted(labeled["Label"].unique()))}
    labeled["Label"] = labeled["Label"].map(mapping).astype(int)
    print(f"[1] Dropped {len(rare)} rare classes ({len(data) - len(labeled)} rows); "
          f"{labeled['Label'].nunique()} classes retained; mapping={mapping}", flush=True)
    return labeled, mapping, rare


def split_data(data):
    features = data[list(FEATURES)]
    labels = data["Label"]
    splitter = StratifiedKFold(n_splits=round(1 / SPLIT_RATIO), shuffle=True,
                               random_state=RANDOM_STATE)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class in y",
                                category=UserWarning)
        train_indices, test_indices = next(splitter.split(features, labels))
    print(f"[2] Split: train={len(train_indices)}, test={len(test_indices)}", flush=True)
    return (features.iloc[train_indices], features.iloc[test_indices],
            labels.iloc[train_indices], labels.iloc[test_indices])


def make_splits(features, labels, seeds, fold_count):
    if labels.value_counts().min() < fold_count:
        raise ValueError("A class has fewer original samples than CV folds.")
    splits = []
    for seed in seeds:
        splitter = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=seed)
        splits.extend(splitter.split(features, labels))
    return splits


def fit_search(name, features, labels, seed, splits, context):
    search = GridSearchCV(
        build_pipeline(name, seed),
        search_space(name),
        cv=splits,
        scoring=SELECTION_METRIC,
        n_jobs=SEARCH_JOBS,
        pre_dispatch=SEARCH_JOBS,
        refit=False,
        error_score="raise",
    )
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        search.fit(features, labels)
    results = search.cv_results_
    result_path = OUT / "searches" / f"{context}.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search.cv_results_).to_csv(result_path, index=False)
    return results


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {str(key): finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [finite(item) for item in value]
    return value


def config_fingerprint(name, features, labels):
    payload = {
        "model": name,
        "estimator": repr(MODELS[name][0]),
        "space": finite(search_space(name)),
        "features": list(FEATURES),
        "scaled": name in SCALE_MODELS,
        "seeds": list(CV_SEEDS),
        "outer_folds": NESTED_OUTER_CV,
        "inner_folds": NESTED_INNER_CV,
        "selection_metric": SELECTION_METRIC,
        "rare_threshold": RARE_THRESHOLD,
        "split_ratio": SPLIT_RATIO,
        "split_seed": RANDOM_STATE,
        "n_rows": int(len(features)),
        "n_classes": int(labels.nunique()),
        "rows": hashlib.sha256(
            pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()
        ).hexdigest()[:32],
        "targets": hashlib.sha256(
            pd.util.hash_pandas_object(labels, index=True).to_numpy().tobytes()
        ).hexdigest()[:32],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_cache(name, features, labels):
    folder = CACHE / name
    meta, pooled = folder / "fingerprint.json", folder / "pooled.csv"
    if not (meta.exists() and pooled.exists()):
        return None
    if json.loads(meta.read_text(encoding="utf-8"))["fingerprint"] != \
            config_fingerprint(name, features, labels):
        return None
    frame = pd.read_csv(pooled)
    return {seed: frame[frame["seed"] == seed].drop(columns="seed").reset_index(drop=True)
            for seed in CV_SEEDS}


def store_cache(name, features, labels, records, folds):
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat([frame.assign(seed=seed) for seed, frame in records.items()],
              ignore_index=True).to_csv(folder / "pooled.csv", index=False)
    write_json(folder / "folds.json", folds)
    write_json(folder / "fingerprint.json",
               {"fingerprint": config_fingerprint(name, features, labels),
                "model": name,
                "n_rows": int(len(features)),
                "n_classes": int(labels.nunique()),
                "space": finite(search_space(name)),
                "class_labels": sorted(int(label) for label in labels.unique())})


def nested_cv_eval(features, labels):
    class_labels = sorted(int(label) for label in labels.unique())
    records = {}
    for name in MODELS:
        cached = load_cache(name, features, labels)
        if cached is not None:
            print(f"[CV] {name}: cached grid unchanged, reusing {len(CV_SEEDS)} seeds "
                  f"x {NESTED_OUTER_CV} folds", flush=True)
            records.update({(name, seed): frame for seed, frame in cached.items()})
            continue
        print(f"[CV] {name}: searching", flush=True)
        folds_meta = []
        for seed in CV_SEEDS:
            outer_splits = make_splits(features, labels, [seed], NESTED_OUTER_CV)
            write_json(OUT / "splits" / f"outer_seed{seed}.json", [
                {"train_rows": features.index[train].tolist(),
                 "validation_rows": features.index[validation].tolist()}
                for train, validation in outer_splits
            ])
            folds = []
            for fold, (train_indices, validation_indices) in enumerate(outer_splits, start=1):
                context = f"{name}_seed{seed}_fold{fold}"
                train_features, train_labels = features.iloc[train_indices], labels.iloc[train_indices]
                validation_features = features.iloc[validation_indices]
                validation_labels = labels.iloc[validation_indices]
                inner_splits = make_splits(train_features, train_labels, [seed],
                                           NESTED_INNER_CV)
                results = fit_search(name, train_features, train_labels, seed,
                                     inner_splits, context)
                selected = best_index(results)
                estimator = build_pipeline(name, seed).set_params(**results["params"][selected])
                estimator.fit(train_features, train_labels)
                predictions = np.asarray(estimator.predict(validation_features)).reshape(-1)
                probabilities = np.asarray(estimator.predict_proba(validation_features),
                                           dtype=float)
                probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
                folds.append(pd.DataFrame({
                    "row_index": validation_features.index,
                    "actual": np.asarray(validation_labels).reshape(-1),
                    "predicted": predictions,
                    **{f"probability_{int(label)}": probabilities[:, column]
                       for column, label in enumerate(estimator.classes_)},
                }))
                folds_meta.append({
                    "seed": seed, "fold": fold,
                    "parameters": results["params"][selected],
                    "inner_score": float(results["mean_test_score"][selected]),
                })
                accuracy = float(accuracy_score(validation_labels, predictions))
                print(f"[CV] {context}: accuracy={accuracy:.4f}", flush=True)
            records[(name, seed)] = pd.concat(folds, ignore_index=True)
        store_cache(name, features, labels,
                    {seed: records[(name, seed)] for seed in CV_SEEDS}, folds_meta)
    return records, class_labels


def write_baseline(features, labels, class_labels):
    """The do-nothing floor, scored on the same outer folds as the models.

    Every model in nested_cv_summary.csv is scored by metrics_from_arrays on the
    validation side of an outer fold, once per (seed, fold). The baseline is
    produced by walking exactly the same folds -- make_splits(features, labels,
    [seed], NESTED_OUTER_CV) -- and scoring with the same function, so the two
    numbers are comparable. Reusing the partition is not decoration: which class
    is the majority in the training rows, and how the validation rows happen to
    be distributed, both move a dummy's score, so a baseline measured on some
    other partition would not be measuring the thing it is drawn against.

    Nothing here is fitted in the learning sense -- both strategies ignore the
    features entirely -- but they disagree about what "nothing" means, and on this
    metric the disagreement is worth reporting:

        most_frequent   predicts the training fold's majority class for every row.
                        Its accuracy is the majority share (0.232 on this dataset),
                        but its macro F1 is 0.031: it scores 0 on the other 11
                        classes, and macro-F1 averages over classes rather than
                        over rows. This is "one class, no information".
        stratified      draws a class per row from the training fold's class
                        priors, so it at least knows the base rates. Its accuracy
                        is *lower* (0.145 -- spreading the guesses over 12 classes
                        loses most of them) while its macro F1 is *higher* (0.086,
                        because the other 11 classes now earn a small non-zero F1
                        instead of a guaranteed zero).

    That inversion is why both are here. A single averaged "baseline" number would
    hide the fact that which dummy is the steeper floor depends entirely on the
    metric -- and that in turn is the answer to "how much of the score is learned
    versus bought by the class priors".

    The spread is reported at the SEED level, and a seed's own value is its four
    folds pooled into one set and scored once -- the same aggregation write_tables
    gives a model (overall_metrics_of over the concatenated folds), not the mean of
    four per-fold scores. Those two weigh the folds differently whenever a fold
    holds a different number of rows, so a baseline aggregated one way and drawn
    against bars aggregated the other would be off by exactly that much. See the
    comment on per_class_summary in write_tables for why the seed level and not the
    fold level: an SD over three values that are themselves averages over folds is
    narrower than the fold-to-fold spread, so a band built from the 12 individual
    folds would sit wider than the bars' error bars purely because of the
    aggregation, and would read as "the baseline is less stable" when nothing of
    the sort was measured. The individual fold scores are written to the file
    anyway, so the fold-level spread stays auditable.

    No caching: nested_cv_eval caches because a grid search is expensive, while
    this is 2 strategies x 3 seeds x 4 folds = 24 fits on a 947-row table, most of
    which is sklearn's own input checking. It also has nothing to force-recompute,
    since there is no search to re-run and no parameter that could drift.

    Two sanity checks worth reading the output against. most_frequent's MCC is
    exactly 0 (a single-class predictor has no correlation with the truth) and its
    macro AUC is exactly 0.5 (a one-hot probability column carries no ranking at
    all). Those are identities, not coincidences: if either wanders off, the fold,
    the scorer or the probability column order has gone wrong somewhere.
    """
    seed_rows = []
    for strategy in DUMMY_STRATEGIES:
        for seed in CV_SEEDS:
            actual, predicted, probabilities, fold_scores = [], [], [], []
            for train_indices, validation_indices in make_splits(
                    features, labels, [seed], NESTED_OUTER_CV):
                training_labels = labels.iloc[train_indices]
                validation_labels = labels.iloc[validation_indices]
                dummy = DummyClassifier(strategy=strategy, random_state=seed)
                dummy.fit(features.iloc[train_indices], training_labels)
                fold_predictions = np.asarray(
                    dummy.predict(features.iloc[validation_indices])).reshape(-1)
                fold_probabilities = np.asarray(
                    dummy.predict_proba(features.iloc[validation_indices]), dtype=float)
                # predict_proba orders its columns by dummy.classes_, while
                # metrics_from_arrays reads them as if they were in class_labels
                # order. The two are equal on every fold here -- the outer splits
                # are stratified and make_splits refuses a class with fewer rows
                # than folds, so all 12 classes are always present -- but the
                # gather states that rather than relying on it.
                order = [list(dummy.classes_).index(label) for label in class_labels]
                fold_probabilities = fold_probabilities[:, order]
                fold_probabilities = (fold_probabilities
                                      / fold_probabilities.sum(axis=1, keepdims=True))
                actual.append(np.asarray(validation_labels).reshape(-1))
                predicted.append(fold_predictions)
                probabilities.append(fold_probabilities)
                fold_scores.append(metrics_from_arrays(
                    validation_labels, fold_predictions, fold_probabilities,
                    class_labels))
            # Score the seed by POOLING its four validation folds and scoring once,
            # which is what write_tables does to a model's seed -- overall_metrics_of
            # on the concatenated frame -- and not the mean of four per-fold scores.
            # The two weigh the folds differently whenever they hold different
            # numbers of rows, and the number that ends up beside a model's error bar
            # is the pooled one. fold_scores is kept only so a reader can see the
            # spread the pooling hides.
            values = metrics_from_arrays(np.concatenate(actual),
                                         np.concatenate(predicted),
                                         np.concatenate(probabilities, axis=0),
                                         class_labels)
            seed_rows.append({"strategy": strategy, "seed": seed,
                              "n_rows": int(len(np.concatenate(actual))),
                              **values, "folds": fold_scores})

    entries = []
    for strategy in DUMMY_STRATEGIES:
        rows = [row for row in seed_rows if row["strategy"] == strategy]
        entry = {"strategy": strategy, "metric": SELECTION_METRIC,
                 "n_seeds": len(CV_SEEDS), "n_outer_folds": NESTED_OUTER_CV,
                 "n_scores": len(CV_SEEDS) * NESTED_OUTER_CV}
        for metric in OVERALL_METRICS:
            # One value per seed now (the pooled score above), so this mean and SD
            # are exactly the *_pooled_mean / *_pooled_std pair the models report --
            # same quantity, same three points, same ddof.
            per_seed = np.array([row[metric] for row in rows], dtype=float)
            entry[f"{metric}_mean"] = float(per_seed.mean())
            entry[f"{metric}_std"] = float(per_seed.std(ddof=1))
            entry[f"{metric}_min"] = float(per_seed.min())
            entry[f"{metric}_max"] = float(per_seed.max())
        entries.append(entry)

    write_json(OUT / "nested_cv_baseline.json",
               {"metric": SELECTION_METRIC, "strategies": entries,
                "per_seed": seed_rows})
    selection_column = SELECTION_COLUMN[SELECTION_METRIC]
    for entry in entries:
        print(f"[CV] Baseline DummyClassifier({entry['strategy']}): "
              f"{SELECTION_METRIC}={entry[f'{selection_column}_mean']:.4f} "
              f"± {entry[f'{selection_column}_std']:.4f} "
              f"over {entry['n_seeds']} seeds x {entry['n_outer_folds']} folds",
              flush=True)
    return entries


def per_fold_rows(records, name, features, labels, class_labels):
    """The per-class metrics of each outer fold, one row per class per fold.

    The fold split is rebuilt rather than stored: `make_splits` is deterministic in
    (seed, row order), so this recovers the same 12 validation folds the CV scored
    without widening the cached record format. These rows are *not* what
    `nested_cv_per_class.csv` holds -- that table stays a per-seed aggregate, so the
    cache files, the figures and every downstream reader keep their shape. These
    rows exist only to give the per-class summary a spread taken over the 12 folds,
    which is the unit the CV actually repeated.
    """
    frame = pd.concat([records[(name, seed)].assign(seed=seed) for seed in CV_SEEDS],
                      ignore_index=True)
    rows = []
    for seed in CV_SEEDS:
        seed_frame = frame[frame["seed"] == seed]
        outer_splits = make_splits(features, labels, [seed], NESTED_OUTER_CV)
        for fold, (_train, validation) in enumerate(outer_splits, start=1):
            validation_rows = features.index[validation]
            fold_frame = seed_frame[seed_frame["row_index"].isin(validation_rows)]
            if len(fold_frame) != len(validation_rows):
                raise ValueError(
                    f"{name}/seed {seed}/fold {fold}: {len(fold_frame)} pooled rows "
                    f"match the validation rows, expected {len(validation_rows)}. The "
                    f"cached folds and the rebuilt split disagree."
                )
            for entry in per_class_rows(fold_frame, class_labels):
                rows.append({"model": name, "seed": seed, "fold": fold, **entry})
    return rows


def write_tables(records, class_labels, features, labels):
    pooled_dir = OUT / "pooled"
    pooled_dir.mkdir(parents=True, exist_ok=True)
    models = [name for name in MODELS if (name, CV_SEEDS[0]) in records]
    overall_rows, class_rows, fold_class_rows = [], [], []
    for name in models:
        for seed in CV_SEEDS:
            frame = records[(name, seed)]
            present = sorted(int(label) for label in frame["actual"].unique())
            if present != class_labels:
                raise ValueError(f"{name}/seed {seed} pooled folds hold classes {present}, "
                                 f"not {class_labels}; the outer folds are not a partition.")
            values = overall_metrics_of(frame, class_labels)
            overall_rows.append({"model": name, "seed": seed, "n_rows": len(frame), **values})
            for entry in per_class_rows(frame, class_labels):
                class_rows.append({"model": name, "seed": seed, **entry})
            print(f"[CV] Pooled {name} seed {seed}: {len(frame)} rows, "
                  f"accuracy={values['accuracy']:.4f}, macro_F1={values['macro_F1']:.4f}",
                  flush=True)
        fold_class_rows.extend(per_fold_rows(records, name, features, labels, class_labels))
    overall = pd.DataFrame(overall_rows)
    per_class = pd.DataFrame(class_rows)
    fold_per_class = pd.DataFrame(fold_class_rows)
    overall.to_csv(pooled_dir / "nested_cv_pooled_seed.csv", index=False)
    per_class.to_csv(pooled_dir / "nested_cv_per_class_pooled_seed.csv", index=False)

    overall_summary = (overall.groupby("model", sort=False)[list(OVERALL_METRICS)]
                       .agg(["mean", "std", "min", "max"]))
    # The per-class spread comes from the 12 outer folds, not from the three
    # seed-level aggregates above: the fold is the unit the CV repeated, and an SD
    # over three values that are themselves averages over folds is several times
    # narrower than the fold-to-fold spread the table is meant to convey.
    per_class_summary = (fold_per_class.groupby(["model", "label"], sort=False)
                         [list(PER_CLASS_METRICS)].agg(["mean", "std", "min", "max"]))
    overall_summary.to_csv(pooled_dir / "nested_cv_pooled_summary.csv", index=False)
    per_class_summary.reset_index().to_csv(
        pooled_dir / "nested_cv_per_class_pooled_summary.csv", index=False)
    per_class[["model", "label"] + list(PER_CLASS_METRICS)].to_csv(
        OUT / "nested_cv_per_class.csv", index=False)

    summary = pd.DataFrame({"model": models})
    for metric in OVERALL_METRICS:
        summary[f"{metric}_pooled_mean"] = [
            float(overall.loc[overall["model"] == name, metric].mean()) for name in models
        ]
        summary[f"{metric}_pooled_std"] = [
            float(overall.loc[overall["model"] == name, metric].std(ddof=1)) for name in models
        ]
    summary["mean"] = summary["accuracy_pooled_mean"]
    summary["std"] = summary["accuracy_pooled_std"]
    summary["folds"] = [int((overall["model"] == name).sum() * NESTED_OUTER_CV)
                        for name in models]
    summary["n_seeds"] = len(CV_SEEDS)
    summary["n_outer_folds"] = NESTED_OUTER_CV
    summary["selection_metric"] = SELECTION_METRIC
    summary.to_csv(OUT / "nested_cv_summary.csv", index=False)

    selection_column = f"{SELECTION_COLUMN[SELECTION_METRIC]}_pooled_mean"
    best_name = summary.loc[summary[selection_column].idxmax(), "model"]
    with pd.option_context("display.width", 220):
        print(f"[CV] Nested CV, pooled within seed, mean over {len(CV_SEEDS)} seeds "
              f"(selection metric: {SELECTION_METRIC}):\n"
              + overall_summary[[(metric, "mean") for metric in OVERALL_METRICS]]
              .round(4).to_string(), flush=True)
        print(f"[CV] Nested CV per class, mean over {NESTED_OUTER_CV} outer folds "
              f"x {len(CV_SEEDS)} seeds:\n"
              + per_class_summary[[(metric, "mean") for metric in PER_CLASS_METRICS]]
              .round(4).to_string(), flush=True)
    print(f"[CV] Best algorithm by pooled {SELECTION_METRIC}: {best_name}", flush=True)
    return best_name, summary


def fit_best_model(name, features, labels):
    splits = make_splits(features, labels, CV_SEEDS, NESTED_INNER_CV)
    results = fit_search(name, features, labels, RANDOM_STATE, splits, "final_search")
    selected = best_index(results)
    parameters = results["params"][selected]
    model = build_pipeline(name, RANDOM_STATE).set_params(**parameters)
    model.fit(features, labels)
    selection = {
        "best_name": name,
        "parameters": parameters,
        "inner_score": float(results["mean_test_score"][selected]),
        "selection_metric": SELECTION_METRIC,
    }
    write_json(OUT / "final_selection.json", selection)
    print(f"[Selection] {name}: {parameters}", flush=True)
    return model, selection


def final_eval(model, features, labels, mapping):
    predictions = np.asarray(model.predict(features)).reshape(-1)
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    class_labels = np.asarray(model.classes_)
    values = metrics_from_arrays(labels, predictions, probabilities, class_labels)
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Invalid probability predictions.")
    inverse_mapping = {encoded: original for original, encoded in mapping.items()}

    prediction_table = pd.DataFrame({
        "row_index": features.index,
        "actual_encoded": np.asarray(labels).reshape(-1),
        "predicted_encoded": predictions,
        "actual_label": [inverse_mapping[int(label)] for label in labels],
        "predicted_label": [inverse_mapping[int(label)] for label in predictions],
    })
    for column, label in enumerate(class_labels):
        prediction_table[f"probability_label_{inverse_mapping[int(label)]}"] = \
            probabilities[:, column]
    prediction_table.to_csv(OUT / "test_predictions.csv", index=False)

    frame = pd.DataFrame({
        "actual": np.asarray(labels).reshape(-1),
        "predicted": predictions,
        **{f"probability_{int(label)}": probabilities[:, column]
           for column, label in enumerate(class_labels)},
    })
    matrix = confusion_matrix(labels, predictions, labels=class_labels)
    class_rows = per_class_rows(frame, class_labels)
    for entry in class_rows:
        entry["original_label"] = inverse_mapping[int(entry["label"])]
    pd.DataFrame(class_rows)[["label", "original_label"] + list(PER_CLASS_METRICS)] \
        .rename(columns={"label": "encoded_label"}).to_csv(OUT / "test_per_class.csv",
                                                          index=False)
    original_labels = [inverse_mapping[int(label)] for label in class_labels]
    pd.DataFrame(matrix, index=original_labels, columns=original_labels).to_csv(
        OUT / "confusion_matrix.csv")
    write_json(OUT / "final_metrics.json", values)
    print("[Test] " + ", ".join(f"{metric}={values[metric]:.4f}"
                                for metric in OVERALL_METRICS), flush=True)
    return values


if __name__ == "__main__":
    started = time.perf_counter()
    if OUT.exists():
        for path in OUT.iterdir():
            if path == CACHE:
                continue
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    data = pd.read_csv(DATA_PATH)
    validate_data(data)
    write_json(OUT / "run_manifest.json", {
        "data_path": str(DATA_PATH.resolve()),
        "n_rows": int(len(data)),
        "models": list(MODELS),
        "seeds": list(CV_SEEDS),
        "jobs": SEARCH_JOBS,
        "outer_folds": NESTED_OUTER_CV,
        "inner_folds": NESTED_INNER_CV,
        "grids": {name: MODELS[name][1] for name in MODELS},
        "split_seed": RANDOM_STATE,
        "selection_metric": SELECTION_METRIC,
        "metrics_reported": list(OVERALL_METRICS),
        "per_class_metrics_reported": list(PER_CLASS_METRICS),
        "baseline_strategies": list(DUMMY_STRATEGIES),
    })
    labeled, mapping, rare = prepare_labeled_data(data)
    write_json(OUT / "label_mapping.json", {
        "original_to_encoded": mapping,
        "dropped_rare_labels": rare,
        "rule": f"labels other than 0 below {RARE_THRESHOLD:.0%} of the full dataset",
    })
    train_features, test_features, train_labels, test_labels = split_data(labeled)

    assignment = pd.DataFrame({"row_index": data.index,
                               "original_label": data["Label"],
                               "encoded_label": labeled["Label"],
                               "split": "dropped"})
    assignment.loc[train_features.index, "split"] = "train"
    assignment.loc[test_features.index, "split"] = "test"
    assignment.to_csv(OUT / "data_split.csv", index=False)

    records, class_labels = nested_cv_eval(train_features, train_labels)
    best_name, summary = write_tables(records, class_labels,
                                      train_features, train_labels)
    # The do-nothing floor, on the same folds. Written to its own file rather than
    # as a row of nested_cv_summary.csv: that table's `model` column is what the
    # comparison figure draws bars from, and model_order() sorts unknown names last
    # instead of refusing them, so a "Dummy" row there would quietly become a
    # seventh bar rather than the reference line it is meant to be.
    write_baseline(train_features, train_labels, class_labels)

    model, selection = fit_best_model(best_name, train_features, train_labels)
    joblib.dump({"model": model, "params": selection["parameters"],
                 "best_name": best_name, "label_mapping": mapping,
                 "features": list(FEATURES)}, OUT / "best_model.joblib")

    metrics = final_eval(model, test_features, test_labels, mapping)
    pooled = pd.read_csv(OUT / "pooled" / "nested_cv_pooled_seed.csv")
    per_class = pd.read_csv(OUT / "pooled" / "nested_cv_per_class_pooled_seed.csv")
    lines = [
        "CageMind run summary",
        f"Selected algorithm: {best_name}",
        f"Selected hyperparameters: {selection['parameters']}",
        f"Total wall-clock time: {time.perf_counter() - started:.1f} s",
        "",
        "Test-split metrics:",
    ]
    lines.extend(f"  {metric}: {metrics[metric]:.6f}" for metric in OVERALL_METRICS)
    lines.extend([
        "  confusion matrix: confusion_matrix.csv (rows = actual, columns = predicted)",
        "  per class: test_per_class.csv",
        "",
        "Nested CV, pooled within each seed and averaged over seeds:",
        pooled.groupby("model", sort=False)[list(OVERALL_METRICS)].mean().round(3).to_string(),
        "",
        "Nested CV per class, pooled within each seed, mean over seeds:",
        per_class.groupby(["model", "label"], sort=False)[
            list(PER_CLASS_METRICS)].mean().round(3).to_string(),
        "",
        f"To update the figures: python make_figure.py --source-output {OUT}",
    ])
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(OUT / "run_status.json", {"status": "complete", "best_name": best_name})
    print(f"Done. All artefacts written to: {OUT}", flush=True)
