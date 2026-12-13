"""Infer the deployment CageMind model on the external CageMind/Extra.csv set.

Takes the two decisions build_moca_using_cagevault.py already made rather than making
them again: the algorithm, from the nested CV that ranked the candidates on the
training split (nested_cv_summary.csv), and the hyperparameters, from the search
that fit the final model (final_selection.json).

No GridSearchCV runs here: re-searching the same rows with the same grid can only
return the same point. What does change is the training set -- the deployment
model is refitted on every labelled row of CageVault.csv (rare classes still
dropped by the same rule), with no holdout held back, because the 80/20 split
exists only to estimate generalization and does not belong in a deployed model.

If extra_inference/cagemind_model.joblib already exists, that fitted model is
reused as-is instead of refitting on CageVault.csv -- delete the file to force a
refit. The source build is still checked so a stale saved model cannot be used
after the selected algorithm or hyperparameters change.

Writes everything into extra_inference/ below the build output directory: the
fitted model (cagemind_model.joblib), its summary and the per-row comparison.

    python test_moca_on_extra.py
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import build_moca_using_cagevault as build
import config as config


BASE = Path(__file__).resolve().parent
EXTRA_PATH = BASE / "Extra.csv"
OUTPUT_NAME = "extra_inference"


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def validate_extra(data):
    missing = sorted(set(config.FEATURES) - set(data.columns))
    if missing:
        raise ValueError(f"Extra.csv is missing feature columns: {missing}")
    numeric = data[list(config.FEATURES)].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Extra.csv contains missing or nonfinite feature values.")
    for feature in config.COUNT_FEATURES:
        values = numeric[feature].to_numpy()
        if np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError(f"Extra.csv has invalid count values in {feature}.")
    return numeric


def load_source_manifest(source_output):
    status = read_json(source_output / "run_status.json")
    if status["status"] != "complete":
        raise ValueError("Source build must be complete before extra inference.")
    return read_json(source_output / "run_manifest.json")


def select_algorithm(source_output):
    summary = pd.read_csv(source_output / "nested_cv_summary.csv")
    candidates = summary.copy()
    order = {name: index for index, name in enumerate(config.MODELS)}
    if not candidates["model"].isin(order).all():
        unknown = sorted(set(candidates["model"]) - set(order))
        raise ValueError(f"nested_cv_summary.csv names unknown models: {unknown}")
    selection_metric = config.SELECTION_METRIC
    selection_column = (
        f"{build.SELECTION_COLUMN[selection_metric]}_pooled_mean"
        if selection_metric in build.SELECTION_COLUMN else f"{selection_metric}_pooled_mean"
    )
    missing = [column for column in (selection_column, "accuracy_pooled_mean")
               if column not in candidates.columns]
    if missing:
        raise ValueError(
            f"nested_cv_summary.csv has no column(s) {missing}, so the algorithm "
            f"cannot be selected on the metric the search optimized. Rerun "
            f"build_moca_using_cagevault.py: the summary carries the pooled "
            f"metrics only as of the revision that added them."
        )
    candidates["model_order"] = candidates["model"].map(order)
    candidates = candidates.sort_values(
        [selection_column, "accuracy_pooled_mean", "model_order"],
        ascending=[False, False, True]
    )
    return candidates.iloc[0].drop(labels="model_order").to_dict()


def load_selection(source_output, model_name):
    selection = read_json(source_output / "final_selection.json")
    if selection["best_name"] != model_name:
        raise ValueError(
            f"final_selection.json is for {selection['best_name']!r}, "
            f"but nested CV ranked {model_name!r} first; the source build is inconsistent."
        )
    return selection["parameters"], selection["inner_score"]


def load_training():
    training_data = pd.read_csv(config.DATA_PATH)
    build.validate_data(training_data)
    labeled, mapping, rare = build.prepare_labeled_data(training_data)
    return labeled[list(config.FEATURES)], labeled["Label"], mapping, rare


def build_model(model_name, parameters, train_features, train_labels):
    pipeline = build.build_pipeline(model_name, config.RANDOM_STATE)
    model = pipeline.set_params(**parameters)
    model.fit(train_features, train_labels)
    return model


def load_existing_model(model_path):
    artifact = joblib.load(model_path)
    required = {"model", "model_name", "parameters", "label_mapping",
                "dropped_rare_labels", "features", "fit_rows"}
    missing = sorted(required - set(artifact))
    if missing:
        raise ValueError(
            f"{model_path} is missing {missing}; delete it to refit from CageVault.csv."
        )
    if list(artifact["features"]) != list(config.FEATURES):
        raise ValueError(
            f"{model_path} was fitted on features {list(artifact['features'])}, "
            f"but config.FEATURES is {list(config.FEATURES)}; delete it to refit."
        )
    return artifact


def infer_model(model, source_data, extra_features, mapping):
    encoded_predictions = np.asarray(model.predict(extra_features), dtype=int)
    probabilities = np.asarray(model.predict_proba(extra_features), dtype=float)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    inverse_mapping = {int(encoded): int(original) for original, encoded in mapping.items()}
    result = source_data.copy()
    result["CageMind model"] = model.named_steps["model"].estimator_.__class__.__name__
    result["CageMind predicted label"] = [
        inverse_mapping[int(label)] for label in encoded_predictions
    ]
    if "Ground Truth" in result.columns:
        ground_truth = pd.to_numeric(result["Ground Truth"], errors="coerce")
        result["CageMind matches Ground Truth"] = (
            result["CageMind predicted label"].eq(ground_truth).fillna(False).astype(bool)
        )
    result["CageMind predicted encoded label"] = encoded_predictions
    result["CageMind predicted probability"] = probabilities.max(axis=1)
    for column, encoded_label in enumerate(model.classes_):
        original_label = inverse_mapping[int(encoded_label)]
        result[f"CageMind probability label {original_label}"] = probabilities[:, column]
    return result, encoded_predictions, probabilities


def ground_truth_metrics(source_data, encoded_predictions, mapping):
    if "Ground Truth" not in source_data.columns:
        return {}
    ground_truth = pd.to_numeric(source_data["Ground Truth"], errors="coerce")
    if ground_truth.isna().any():
        return {}
    encoded_truth = [mapping[int(label)] for label in ground_truth.astype(int)]
    return {
        "ground_truth_rows": int(len(encoded_truth)),
        "accuracy_on_extra": float(accuracy_score(encoded_truth, encoded_predictions)),
        "macro_f1_on_extra": float(f1_score(
            encoded_truth, encoded_predictions, average="macro", zero_division=0
        )),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", type=Path, default=build.OUT,
                        help="Output directory of build_moca_using_cagevault.py (default: CageMind/output).")
    return parser.parse_args()


def main():
    args = parse_args()
    source_output = args.source_output.resolve()
    extra_output = source_output / OUTPUT_NAME
    model_path = extra_output / "cagemind_model.joblib"
    source_manifest = load_source_manifest(source_output)
    extra_source = pd.read_csv(EXTRA_PATH)
    extra_features = validate_extra(extra_source)

    selection = select_algorithm(source_output)
    model_name = selection["model"]
    parameters, inner_accuracy = load_selection(source_output, model_name)
    print(f"Source build: {source_output}", flush=True)
    print(f"Best nested CV algorithm: {model_name}, "
          f"outer accuracy={selection['mean']:.6f}", flush=True)
    print(f"Reusing its tuned hyperparameters: {parameters}", flush=True)

    if model_path.exists():
        artifact = load_existing_model(model_path)
        if artifact["model_name"] != model_name or artifact["parameters"] != parameters:
            raise ValueError(
                f"{model_path} was fitted for {artifact['model_name']!r} with "
                f"{artifact['parameters']}, but the source build now selects "
                f"{model_name!r} with {parameters}; delete the saved model to refit."
            )
        model = artifact["model"]
        mapping = artifact["label_mapping"]
        rare = artifact["dropped_rare_labels"]
        fit_rows = int(artifact["fit_rows"])
        print(f"Reusing the fitted model at {model_path} "
              f"({fit_rows} training rows); not refitting from CageVault.csv.", flush=True)
    else:
        train_features, train_labels, mapping, rare = load_training()
        print(f"Deployment refit: {len(train_features)} rows "
              f"(the full set after dropping rare classes, no holdout), "
              f"n_classes={train_labels.nunique()}", flush=True)
        model = build_model(model_name, parameters, train_features, train_labels)
        fit_rows = int(len(train_features))
        extra_output.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": model,
            "model_name": model_name,
            "parameters": parameters,
            "label_mapping": mapping,
            "dropped_rare_labels": rare,
            "features": list(config.FEATURES),
            "fit_rows": fit_rows,
            "source_output": str(source_output),
        }, model_path)
        print(f"Model saved: {model_path}", flush=True)

    result, predictions, _ = infer_model(model, extra_source, extra_features, mapping)
    metrics = ground_truth_metrics(extra_source, predictions, mapping)
    comparison = extra_source[
        [column for column in ("cage", "Ground Truth") if column in extra_source.columns]
    ].copy()
    comparison["predicted label"] = result["CageMind predicted label"]
    if "Ground Truth" in extra_source.columns:
        comparison["matches Ground Truth"] = result["CageMind matches Ground Truth"]

    summary = {
        "source_output": str(source_output),
        "extra_path": str(EXTRA_PATH.resolve()),
        "training_data_path": source_manifest["data_path"],
        "training_data_rows": source_manifest["n_rows"],
        "nested_cv_best_algorithm": model_name,
        "nested_cv_mean_accuracy": float(selection["mean"]),
        "nested_cv_std_accuracy": float(selection["std"]),
        "nested_cv_outer_folds": int(selection["folds"]),
        "build_final_inner_accuracy": float(inner_accuracy),
        "hyperparameters_reused_from_build": parameters,
        "deployment_fit_rows": fit_rows,
        "dropped_rare_labels": rare,
        "model_path": str(model_path),
        "prediction_rows": len(predictions),
        **metrics,
    }
    write_json(model_path.with_suffix(".summary.json"), summary)
    pd.DataFrame([summary]).to_csv(model_path.with_suffix(".summary.csv"), index=False)
    comparison.to_csv(model_path.with_suffix(".predictions.csv"), index=False)
    print(f"Inferred {len(predictions)} rows; the row-by-row comparison is in "
          f"{model_path.with_suffix('.predictions.csv').name}", flush=True)
    if metrics:
        print(f"Matches Ground Truth: "
              f"{int(metrics['accuracy_on_extra'] * len(predictions))}"
              f"/{len(predictions)}", flush=True)
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
