import os
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import OrderedDict

from utils import RunArtifacts


def load_run(run_dir):
    artifacts = RunArtifacts(run_dir)

    if not artifacts.exists('config.json'):
        raise FileNotFoundError(f"Config file not found: {run_dir}/config.json")
    if not artifacts.exists('model.pkl'):
        raise FileNotFoundError(f"Model file not found: {run_dir}/model.pkl")
    if not artifacts.exists('data_schema.json'):
        raise FileNotFoundError(
            f"Data schema not found: {run_dir}/data_schema.json. "
            f"Please ensure the model was trained with schema saving enabled."
        )

    config = artifacts.load_config()
    model = artifacts.load_model()
    schema = artifacts.load_data_schema()

    return config, model, schema, artifacts


def load_input_data(input_path):
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()

    if suffix == '.json':
        with open(input_path, 'r') as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        df = pd.DataFrame(data)
    elif suffix == '.csv':
        df = pd.read_csv(input_path)
    else:
        raise ValueError(f"Unsupported input format: {suffix}. Use .json or .csv")

    return df


def align_features(input_df, schema):
    expected_features = schema.get('n_features')
    expected_dtype = schema.get('dtype', 'float64')
    feature_names = schema.get('feature_names')

    if feature_names is not None:
        missing_cols = [col for col in feature_names if col not in input_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        input_df = input_df[feature_names]

    X = input_df.values.astype(expected_dtype)

    if X.shape[1] != expected_features:
        raise ValueError(
            f"Input data has {X.shape[1]} features, but model expects {expected_features}. "
            f"Input columns: {list(input_df.columns)}"
        )

    return X


def is_classification_model(config):
    optimizer = config.get('optimizer', '')
    return 'classification' in optimizer.lower()


def get_confidence_info(model, X, is_classification):
    confidence = {}

    if is_classification:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)
            confidence['probabilities'] = proba.tolist()
            confidence['max_probability'] = np.max(proba, axis=1).tolist()
            if hasattr(model, 'classes_'):
                confidence['classes'] = model.classes_.tolist()
        elif hasattr(model, 'decision_function'):
            df_val = model.decision_function(X)
            confidence['decision_function'] = df_val.tolist()
        else:
            confidence['note'] = 'Model does not support probability or decision function output'
    else:
        preds = model.predict(X)
        confidence['prediction_mean'] = float(np.mean(preds))
        confidence['prediction_std'] = float(np.std(preds))
        confidence['prediction_min'] = float(np.min(preds))
        confidence['prediction_max'] = float(np.max(preds))

    return confidence


def predict(run_dir, input_path, output_path=None):
    config, model, schema, artifacts = load_run(run_dir)
    is_classification = is_classification_model(config)

    print(f"Model type: {'Classification' if is_classification else 'Regression'}")
    print(f"Training data schema: {schema}")

    input_df = load_input_data(input_path)
    print(f"Loaded {len(input_df)} samples from {input_path}")

    X = align_features(input_df, schema)

    y_pred = model.predict(X)
    confidence = get_confidence_info(model, X, is_classification)

    results = OrderedDict([
        ('model_type', 'classification' if is_classification else 'regression'),
        ('num_samples', len(X)),
        ('predictions', y_pred.tolist()),
        ('confidence', confidence),
        ('feature_names', input_df.columns.tolist())
    ])

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {output_path}")
    else:
        print(json.dumps(results, indent=2))

    return results


def main():
    parser = argparse.ArgumentParser(description='Model prediction from saved run')
    parser.add_argument('-r', '--run_dir', required=True, type=str,
                        help='Path to the saved run directory (containing model.pkl, config.json, and data_schema.json)')
    parser.add_argument('-i', '--input', required=True, type=str,
                        help='Path to input data file (.json or .csv)')
    parser.add_argument('-o', '--output', default=None, type=str,
                        help='Path to output result file (.json). If not provided, prints to console.')

    args = parser.parse_args()
    predict(args.run_dir, args.input, args.output)


if __name__ == '__main__':
    main()
