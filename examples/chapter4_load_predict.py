import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from utils import ArtifactManager, PredictionExamples, predict_with_examples, print_prediction_result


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

    print("\nChapter 4: Model Loading and Prediction with Unified Examples")
    print("=" * 60)

    schema = am.load_data_schema()
    print(f"Task Type: {schema.task_type}")
    print(f"Number of Features: {schema.num_features}")
    print(f"Feature Names: {schema.feature_names}")
    print(f"Data Type: {schema.dtype}")
    print("-" * 60)

    model = am.load_model()
    examples = am.load_prediction_examples()
    result = predict_with_examples(model, examples)

    print_prediction_result(result)

    return result


if __name__ == "__main__":
    main()
