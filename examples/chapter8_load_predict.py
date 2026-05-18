import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from utils import ArtifactManager, PredictionExamples, predict_with_examples


def find_latest_model_dir(base_dir="saved/Classification"):
    base_path = Path(base_dir)
    if not base_path.exists():
        return None

    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs:
        return None

    subdirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return subdirs[0]


def main():
    model_dir = find_latest_model_dir()

    if model_dir is None:
        print(f"Model directory not found in saved/Classification")
        print("Please train a model first using: python main.py -c configs/config_classification.json")
        return

    print(f"Using model from: {model_dir}")

    am = ArtifactManager(model_dir)

    print("\nChapter 8: Custom Prediction Examples and Integration")
    print("=" * 60)

    schema = am.load_data_schema()
    print(f"Task Type: {schema.task_type}")
    print(f"Number of Features: {schema.num_features}")
    print(f"Feature Names: {schema.feature_names}")
    print("-" * 60)

    model = am.load_model()

    print("\n=== Using pre-generated examples from artifacts ===")
    examples = am.load_prediction_examples()
    result_default = predict_with_examples(model, examples)
    for i, (example, pred) in enumerate(zip(result_default["input_examples"], result_default["predictions"])):
        print(f"Default Sample {i + 1}: Class {pred}")

    print("\n=== Generating custom examples (5 samples) via ArtifactManager ===")
    custom_examples = PredictionExamples.from_schema(schema, num_samples=5)
    am.save_prediction_examples(custom_examples)
    custom_result = predict_with_examples(model, custom_examples)

    for i in range(len(custom_result["input_examples"])):
        print(f"Custom Sample {i + 1}: Class {custom_result['predictions'][i]}")

    print("\n=== Manual prediction example ===")
    num_features = schema.num_features
    manual_input = np.array([[5.1, 3.5, 1.4, 0.2] + [0.0] * (num_features - 4)])[:, :num_features]
    manual_pred = model.predict(manual_input)
    print(f"Manual input => Class {manual_pred[0]}")

    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(manual_input)
        print(f"Class probabilities: {proba[0]}")

    return result_default


if __name__ == "__main__":
    main()
